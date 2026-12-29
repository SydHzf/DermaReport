"""Local DermReport screen. Research demo, not a diagnosis.

    python -m dermareport.app

One photo goes through the saved U-Net, the five ResNet seeds, and the
training Bayesian network. The action uses the frozen validation policy
in outputs/validation_policy.json. Dropout passes match the saved tables.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import abcd
from . import bn
from . import classifier
from . import config
from . import decide
from . import free_energy
from . import preprocess
from . import train_resnet
from . import train_unet
from . import ui

DEMO_PASSES = config.MC_DROPOUT_PASSES


def _policy() -> dict:
    path = config.OUT_DIR / "validation_policy.json"
    if not path.exists():
        raise FileNotFoundError("outputs/validation_policy.json is missing. Run evaluate_hypotheses.py first.")
    return json.loads(path.read_text())


def _load_models():
    device = torch.device("cpu")
    unet_model, blob = train_unet.load_model(config.OUT_DIR / "models" / "unet_best.pt", device)
    resnets = [train_resnet.load_seed(train_resnet.seed_path(seed), device) for seed in config.ENSEMBLE_SEEDS]
    for model in resnets:
        classifier.mc_dropout_on(model)
    network = bn.load(config.OUT_DIR / "bn_model.json")
    return device, unet_model, blob, resnets, network


def _square(rgb: np.ndarray):
    prepared, _mask = preprocess.for_network(rgb, None, size=config.IMG_SIZE)
    # A copy keeps PyTorch from holding a read-only view of the resized photo.
    return np.array(prepared, dtype=np.uint8, copy=True)


def _resnet_batch(square: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(square).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(classifier.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(classifier.IMAGENET_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


def _image_opinion(resnets, square: np.ndarray, temperature: float, passes: int) -> tuple[float, float, float]:
    batch = _resnet_batch(square).repeat(passes, 1, 1, 1)
    seed_means = []
    seed_stds = []
    with torch.no_grad():
        for model in resnets:
            logits = model(batch).view(-1).cpu().numpy().astype(np.float64)
            probs = 1.0 / (1.0 + np.exp(-logits))
            seed_means.append(float(np.mean(logits)))
            seed_stds.append(float(np.std(probs)))
    ensemble_logit = float(np.mean(seed_means))
    seed_probs = 1.0 / (1.0 + np.exp(-np.asarray(seed_means)))
    p_img = float(1.0 / (1.0 + np.exp(-ensemble_logit / temperature)))
    return p_img, float(np.std(seed_probs)), float(np.mean(seed_stds))


def _outline(unet_model, square: np.ndarray, height: int, width: int) -> np.ndarray:
    x = torch.from_numpy(square).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        pred = (torch.sigmoid(unet_model(x)) >= config.UNET_THRESHOLD).cpu().numpy()[0, 0]
    return preprocess.mask_to_original(pred, height, width)


def _contours(mask: np.ndarray) -> list[np.ndarray]:
    """Mask outlines as x, y fractions of the photo, for drawing only."""
    height, width = mask.shape[:2]
    found, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # The mask is an enlarged 224-pixel grid. This hides its stair steps on screen.
    slack = max(height, width) / 300
    lines = [cv2.approxPolyDP(line, slack, True).reshape(-1, 2) for line in found]
    return [(line + 0.5) / (width, height) for line in lines if len(line) >= 3]


def _for_screen(rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Keep the laptop panels light. Measurements still use the original photo."""
    height, width = rgb.shape[:2]
    side = max(height, width)
    if side <= max_side:
        return rgb
    scale = max_side / side
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))


def _features(rgb: np.ndarray, mask: np.ndarray) -> dict | None:
    if int((mask > 0).sum()) < 10:
        return None
    return abcd.extract(rgb, mask)


def _example_paths() -> list[list[str]]:
    try:
        from . import data

        frame = data.load_isic2017("val")
    except FileNotFoundError:
        return []
    chosen = []
    for label in (0, 1):
        part = frame[frame["label"] == label]
        if len(part):
            chosen.append(str(part.iloc[0]["path"]))
    if len(frame) > 2:
        chosen.append(str(frame.iloc[2]["path"]))
    # Keep the order stable and drop a repeated path.
    unique = []
    for path in chosen:
        if path not in unique:
            unique.append(path)
    return [[path] for path in unique[:3]]


class Screen:
    def __init__(self):
        self.policy = _policy()
        self.device, self.unet, self.unet_blob, self.resnets, self.network = _load_models()
        self.temperature = float(self.policy["temperature"])
        self.f_ref = float(self.policy["f_ref"])
        self.lam = float(self.policy["policies"][0]["lambda"])

    def _measures(self, frame: pd.DataFrame) -> dict:
        """Each measurement with its training band, as Opinion 2 sees it."""
        bands = self.network.bins(frame)
        out = {}
        for name in ("asymmetry", "border", "colours", "rel_size"):
            band = int(bands[name][0])
            table = self.network.log_cpd[name]
            out[name] = {
                "value": float(frame[name].iloc[0]),
                "band": band,
                "edges": [float(cut) for cut in self.network.edges[name]] if name in self.network.edges else None,
                "ratio": float(np.exp(table[1, band] - table[0, band])),
            }
        return out

    def steps(self, rgb: np.ndarray, passes: int = DEMO_PASSES):
        """Yield (stage, payload) as each stage starts. The last stage is done or problem."""
        if rgb is None:
            raise ValueError("Choose a photo first.")
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        height, width = rgb.shape[:2]
        photo = _for_screen(rgb)
        yield "outline", photo
        square = _square(rgb)
        mask = _outline(self.unet, square, height, width)
        contours = _contours(mask)
        yield "measure", contours
        features = _features(rgb, mask)
        if features is None:
            yield "problem", "The lesion outline is too small to measure, so there is no suggested action."
            return
        frame = pd.DataFrame([features])
        p_feat = float(self.network.predict_proba(frame)[0])
        surprise = float(self.network.surprise(frame)[0])
        yield "opinion", None
        p_img, ensemble_std, mc_std = _image_opinion(self.resnets, square, self.temperature, passes)
        yield "decide", None
        score = float(free_energy.free_energy(p_img, p_feat, surprise))
        action = str(decide.choose_action(p_img, p_feat, score, self.lam))
        values = {
            name: float(np.asarray(column).reshape(-1)[0])
            for name, column in decide.g_values(p_img, p_feat, score, self.lam).items()
        }
        yield "done", {
            "action": action,
            "features": features,
            "measures": self._measures(frame),
            "p_img": p_img,
            "p_feat": p_feat,
            "score": score,
            "f_ref": self.f_ref,
            "lam": self.lam,
            "values": values,
            "ensemble_std": ensemble_std,
            "mc_std": mc_std,
        }


def main() -> None:
    import gradio as gr

    screen = Screen()
    examples = _example_paths()

    def run(image):
        # Outputs: photo input, read button, viewer, new-photo button, print button, report.
        keep = gr.skip()
        hide, show = gr.update(visible=False), gr.update(visible=True)
        photo, contours = None, []
        try:
            for stage, payload in screen.steps(image):
                if stage == "outline":
                    photo = payload
                    view = gr.update(value=ui.viewer(photo, scanning=True), visible=True)
                    yield hide, hide, view, hide, hide, ui.progress(stage)
                elif stage == "measure":
                    contours = payload
                    yield keep, keep, ui.viewer(photo, contours), keep, keep, ui.progress(stage)
                elif stage == "problem":
                    yield keep, keep, keep, show, hide, ui.problem(payload)
                elif stage == "done":
                    yield keep, keep, keep, show, show, ui.report(payload, photo, contours)
                else:
                    yield keep, keep, keep, keep, keep, ui.progress(stage)
        except Exception as exc:
            view = keep if photo is None else ui.viewer(photo, contours)
            yield keep, keep, view, show, hide, ui.problem(str(exc))

    def reset():
        hide = gr.update(visible=False)
        return (
            gr.update(value=None, visible=True),
            gr.update(visible=True, interactive=False),
            gr.update(value="", visible=False),
            hide,
            hide,
            ui.idle(),
        )

    theme = gr.themes.Base(
        primary_hue="cyan",
        neutral_hue="slate",
        font=[
            gr.themes.Font("Segoe UI Variable Text"),
            gr.themes.Font("Segoe UI"),
            gr.themes.Font("Helvetica Neue"),
            gr.themes.Font("sans-serif"),
        ],
        font_mono=[gr.themes.Font("Consolas"), gr.themes.Font("monospace")],
    )
    with gr.Blocks(title="DermaReport") as demo:
        gr.HTML(
            ui.header(),
            padding=False,
            js_on_load=(
                "const clearDark = () => {"
                "document.body.classList.remove('dark');"
                "document.documentElement.classList.remove('dark');"
                "};"
                "clearDark();"
                "new MutationObserver(clearDark).observe(document.body, {attributes: true, attributeFilter: ['class']});"
            ),
        )
        with gr.Row():
            with gr.Column(scale=5, min_width=320, elem_classes="dr-noprint"):
                photo_in = gr.Image(type="numpy", label="Dermoscopic photo", height=400, sources=["upload", "clipboard"])
                if examples:
                    gr.Examples(examples=examples, inputs=photo_in, label="ISIC validation examples")
                viewer = gr.HTML(visible=False, padding=False)
                read_button = gr.Button("Read this lesion", variant="primary", size="lg", interactive=False)
                print_button = gr.Button("Print or save as PDF", variant="primary", size="lg", visible=False)
                again_button = gr.Button("Read another photo", size="lg", visible=False)
            with gr.Column(scale=7, min_width=320):
                report = gr.HTML(ui.idle(), elem_id="dr-report", padding=False)
        panels = [photo_in, read_button, viewer, again_button, print_button, report]
        photo_in.change(lambda image: gr.update(interactive=image is not None), inputs=photo_in, outputs=read_button)
        read_button.click(run, inputs=photo_in, outputs=panels, show_progress="hidden")
        again_button.click(reset, outputs=panels)
        print_button.click(None, js="() => { window.print(); }")
    demo.launch(theme=theme, css=ui.CSS, head=ui.HEAD, footer_links=[])


if __name__ == "__main__":
    main()
