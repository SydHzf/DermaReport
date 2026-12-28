"""Local DermReport screen. Research demo, not a diagnosis.

    python -m dermareport.app

One photo goes through the saved U-Net, the five ResNet seeds, and the
training Bayesian network. The action uses the frozen validation policy
in outputs/validation_policy.json. Dropout passes match the saved tables.
"""
from __future__ import annotations

import base64
import html
import io
import json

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

DEMO_PASSES = config.MC_DROPOUT_PASSES
ACTION_WORDS = {
    "report": "Written report",
    "review": "Clinician review",
    "urgent": "Urgent appointment",
}
ACTION_HELP = {
    "report": "The cost rule found a written report to be the cheapest action.",
    "review": "The cost rule sends this lesion to a clinician review.",
    "urgent": "The cost rule sends this lesion to an urgent appointment.",
}
DISCLAIMER = (
    "This is a course research screen. It is not a medical device "
    "and it does not diagnose melanoma."
)
CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
footer {display: none !important;}
body, body.dark, .gradio-container, .dark .gradio-container {
  background: #f4f1ea !important;
  color: #1c242b !important;
}
#dr-banner {border: 1px solid #d7dde3; background: #f7f5f1; padding: 14px 16px; border-radius: 8px; color: #1c242b;}
#dr-banner h1 {margin: 0 0 6px 0; font-size: 28px; color: #1c242b !important;}
#dr-banner p {color: #1c242b !important;}
.dr-card {border: 1px solid #d7dde3; border-radius: 8px; padding: 12px 14px; background: #fff; color: #1c242b;}
.dr-kicker {font-size: 12px; letter-spacing: 0.04em; text-transform: uppercase; color: #5c6770 !important; margin: 0 0 4px 0;}
.dr-value {font-size: 26px; font-weight: 650; margin: 0; color: #1c242b !important;}
.dr-help {margin: 6px 0 0 0; color: #3d474f !important; font-size: 13px; line-height: 1.4;}
.dr-table, .dr-table th, .dr-table td {color: #1c242b !important;}
.dr-action {border-radius: 8px; padding: 16px 18px; color: #fff;}
.dr-action h2 {margin: 0 0 6px 0; font-size: 26px;}
.dr-action p {margin: 0; font-size: 14px;}
.dr-grid {display: grid; grid-template-columns: 1fr 1fr; gap: 10px;}
.dr-grid-4 {display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 10px;}
@media (max-width: 900px) {
  .dr-grid-4 {grid-template-columns: 1fr 1fr;}
}
.dr-table {width: 100%; border-collapse: collapse; font-size: 14px;}
.dr-table th, .dr-table td {border-bottom: 1px solid #e4e8ec; text-align: left; padding: 8px 6px;}
.dr-chosen {font-weight: 700;}
@keyframes dr-fade-up {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes dr-spin { to { transform: rotate(360deg); } }
@keyframes dr-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.55; }
}
#dr-banner { animation: dr-fade-up 0.45s ease; }
#dr-views { animation: dr-fade-up 0.4s ease; }
#dr-report .dr-action, #dr-report .dr-card { animation: dr-fade-up 0.4s ease both; }
#dr-report .dr-grid .dr-card:nth-child(2),
#dr-report .dr-grid-4 .dr-card:nth-child(2) { animation-delay: 0.06s; }
#dr-report .dr-grid-4 .dr-card:nth-child(3) { animation-delay: 0.12s; }
#dr-report .dr-grid-4 .dr-card:nth-child(4) { animation-delay: 0.18s; }
.dr-wait { display: flex; align-items: center; gap: 12px; }
.dr-spinner {
  width: 22px; height: 22px; flex: 0 0 22px;
  border: 3px solid #d7dde3; border-top-color: #3d474f; border-radius: 50%;
  animation: dr-spin 0.8s linear infinite;
}
.dr-wait .dr-value { animation: dr-pulse 1.4s ease-in-out infinite; }
#dr-views .image-frame { min-height: 320px; }
#dr-views img, .dr-outline { width: 100%; height: auto; display: block; border-radius: 6px; animation: dr-fade-up 0.45s ease; }
"""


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


def _overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.array(rgb, copy=True)
    lesion = mask > 0
    if not lesion.any():
        return out
    tint = np.zeros_like(out)
    tint[..., 0] = 220
    tint[..., 1] = 50
    tint[..., 2] = 40
    out[lesion] = (0.6 * out[lesion] + 0.4 * tint[lesion]).astype(np.uint8)
    return out


def _empty_overlay_html() -> str:
    return (
        "<div class='dr-card'>"
        "<p class='dr-kicker'>U-Net outline</p>"
        "<p class='dr-help'>The outline appears after Read this lesion.</p>"
        "</div>"
    )


def _overlay_html(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        "<div class='dr-card'>"
        "<p class='dr-kicker'>U-Net outline</p>"
        f"<img class='dr-outline' alt='U-Net outline' src='data:image/jpeg;base64,{encoded}'>"
        "</div>"
    )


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


def _card(kicker: str, value: str, help_text: str) -> str:
    return (
        "<div class='dr-card'>"
        f"<p class='dr-kicker'>{html.escape(kicker)}</p>"
        f"<p class='dr-value'>{html.escape(value)}</p>"
        f"<p class='dr-help'>{html.escape(help_text)}</p>"
        "</div>"
    )


def _idle_html() -> str:
    return (
        "<div class='dr-card'>"
        "<p class='dr-kicker'>Result</p>"
        "<p class='dr-value'>Waiting for a photo</p>"
        "<p class='dr-help'>Add a dermoscopic photo, or choose an ISIC example. The photo and outline panels appear after that.</p>"
        "</div>"
    )


def _waiting_html() -> str:
    return (
        "<div class='dr-card'>"
        "<p class='dr-kicker'>Result</p>"
        "<div class='dr-wait'>"
        "<div class='dr-spinner'></div>"
        "<p class='dr-value'>Reading the photo</p>"
        "</div>"
        "<p class='dr-help'>The outline, both opinions, and the cost rule are running. "
        "This laptop demo uses five models and 20 dropout passes. The result usually appears in a few seconds.</p>"
        "</div>"
    )


def _error_html(message: str) -> str:
    return (
        "<div class='dr-card'>"
        "<p class='dr-kicker'>Could not read this photo</p>"
        f"<p class='dr-value'>No action</p>"
        f"<p class='dr-help'>{html.escape(message)}</p>"
        f"<p class='dr-help'>{html.escape(DISCLAIMER)}</p>"
        "</div>"
    )


def _result_html(result: dict) -> str:
    action = result["action"]
    colour = {"report": "#1f6b4a", "review": "#8a5a00", "urgent": "#8f1d1d"}[action]
    features = result["features"]
    values = result["values"]
    chosen = action
    rows = []
    for name in ("report", "review", "urgent"):
        mark = "Chosen" if name == chosen else ""
        klass = " class='dr-chosen'" if name == chosen else ""
        rows.append(
            f"<tr{klass}><td>{html.escape(ACTION_WORDS[name])}</td>"
            f"<td>{values[name]:.3f}</td><td>{mark}</td></tr>"
        )
    high = result["score"] >= result["f_ref"]
    check_word = "High self-check" if high else "Usual range"
    check_help = (
        "F is at or above the validation 90th percentile."
        if high
        else "F sits inside the usual validation range."
    )
    return f"""
    <div class="dr-action" style="background:{colour}">
      <p class="dr-kicker" style="color:#f3f3f3">Chosen action</p>
      <h2>{html.escape(ACTION_WORDS[action])}</h2>
      <p>{html.escape(ACTION_HELP[action])}</p>
    </div>
    <div class="dr-grid" style="margin-top:10px">
      {_card("Image opinion", f"{result['p_img']:.1%}", "Temperature-scaled ResNet18 ensemble.")}
      {_card("ABCD opinion", f"{result['p_feat']:.1%}", "Naive Bayes on the four measurements.")}
    </div>
    <div class="dr-grid-4" style="margin-top:10px">
      {_card("Asymmetry", f"{features['asymmetry']:.2f}", "Unmatched fraction after reflection.")}
      {_card("Border", f"{features['border']:.2f}", "Outline length compared with a circle.")}
      {_card("Colours", str(int(features["colours"])), "Dermoscopic colours covering at least 5%.")}
      {_card("Relative size", f"{features['rel_size']:.2f}", "Lesion pixels divided by image pixels.")}
    </div>
    <div class="dr-grid" style="margin-top:10px">
      {_card("Self-check F", f"{result['score']:.2f} nats", check_help)}
      {_card("Self-check", check_word, f"Validation reference is {result['f_ref']:.2f} nats.")}
    </div>
    <div class="dr-card" style="margin-top:10px">
      <p class="dr-kicker">Action costs</p>
      <table class="dr-table">
        <tr><th>Action</th><th>Cost</th><th></th></tr>
        {''.join(rows)}
      </table>
      <p class="dr-help">Costs use the average of the two opinions. λ is {result['lam']:.0f}, the value frozen on validation.
      Ensemble spread {result['ensemble_std']:.3f}. Dropout spread {result['mc_std']:.3f}.</p>
    </div>
    <p class="dr-help" style="margin-top:10px">{html.escape(DISCLAIMER)}</p>
    """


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

    def read(self, rgb: np.ndarray, passes: int = DEMO_PASSES) -> tuple[np.ndarray, dict | None, str | None]:
        if rgb is None:
            raise ValueError("Choose a photo first.")
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        height, width = rgb.shape[:2]
        square = _square(rgb)
        mask = _outline(self.unet, square, height, width)
        picture = _for_screen(_overlay(rgb, mask))
        features = _features(rgb, mask)
        if features is None:
            return picture, None, "The U-Net outline is too small to measure ABCD, so there is no action."
        frame = pd.DataFrame([features])
        p_feat = float(self.network.predict_proba(frame)[0])
        surprise = float(self.network.surprise(frame)[0])
        p_img, ensemble_std, mc_std = _image_opinion(self.resnets, square, self.temperature, passes)
        score = float(free_energy.free_energy(p_img, p_feat, surprise))
        action = str(decide.choose_action(p_img, p_feat, score, self.lam))
        values = {
            name: float(np.asarray(column).reshape(-1)[0])
            for name, column in decide.g_values(p_img, p_feat, score, self.lam).items()
        }
        result = {
            "action": action,
            "features": features,
            "p_img": p_img,
            "p_feat": p_feat,
            "score": score,
            "f_ref": self.f_ref,
            "lam": self.lam,
            "values": values,
            "ensemble_std": ensemble_std,
            "mc_std": mc_std,
        }
        return picture, result, None


def main() -> None:
    import gradio as gr

    screen = Screen()
    examples = _example_paths()

    def run(image):
        yield _empty_overlay_html(), _waiting_html()
        try:
            picture, result, problem = screen.read(image)
        except Exception as exc:
            yield _empty_overlay_html(), _error_html(str(exc))
            return
        if problem:
            yield _overlay_html(picture), _error_html(problem)
            return
        yield _overlay_html(picture), _result_html(result)

    def on_add(image):
        if image is None:
            return (
                gr.update(visible=True, value=None),
                gr.update(visible=False),
                gr.update(value=None),
                _empty_overlay_html(),
                gr.update(visible=False),
                _idle_html(),
            )
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            image,
            _empty_overlay_html(),
            gr.update(visible=True),
            _idle_html(),
        )

    def on_shown(image):
        if image is None:
            return (
                gr.update(visible=True, value=None),
                gr.update(value=None),
                gr.update(visible=False),
                _empty_overlay_html(),
                gr.update(visible=False),
                _idle_html(),
            )
        return (
            gr.update(visible=False),
            gr.update(),
            gr.update(visible=True),
            _empty_overlay_html(),
            gr.update(visible=True),
            _idle_html(),
        )

    theme = gr.themes.Soft(primary_hue="slate", neutral_hue="stone")
    with gr.Blocks(title="DermaReport") as demo:
        gr.HTML(
            "<div id='dr-banner'>"
            "<h1>DermaReport</h1>"
            "<p>Laptop research screen for one dermoscopic photo. "
            "It shows the outline, both opinions, the self-check, and the cost-rule action.</p>"
            f"<p><strong>{html.escape(DISCLAIMER)}</strong> It must not be used to decide care.</p>"
            "</div>",
            js_on_load=(
                "const clearDark = () => {"
                "document.body.classList.remove('dark');"
                "document.documentElement.classList.remove('dark');"
                "};"
                "clearDark();"
                "new MutationObserver(clearDark).observe(document.body, {attributes: true, attributeFilter: ['class']});"
            ),
        )
        adder = gr.Image(type="numpy", label="Add a dermoscopic photo", height=220)
        if examples:
            gr.Examples(examples=examples, inputs=adder, label="ISIC validation examples")
        read_button = gr.Button("Read this lesion", variant="primary", visible=False)
        with gr.Row(visible=False, elem_id="dr-views") as views:
            photo = gr.Image(type="numpy", label="Photo", height=360)
            overlay = gr.HTML(_empty_overlay_html(), elem_id="dr-outline")
        report = gr.HTML(_idle_html(), elem_id="dr-report")
        adder.change(on_add, inputs=adder, outputs=[adder, views, photo, overlay, read_button, report])
        photo.change(on_shown, inputs=photo, outputs=[adder, photo, views, overlay, read_button, report])
        read_button.click(run, inputs=photo, outputs=[overlay, report], show_progress="full")
    demo.launch(theme=theme, css=CSS, footer_links=[])


if __name__ == "__main__":
    main()
