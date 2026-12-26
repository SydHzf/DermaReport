"""Local DermReport screen. Research demo, not a diagnosis.

    python -m dermareport.app

One photo goes through the saved U-Net, the five ResNet seeds, and the
training Bayesian network. The action uses the frozen validation policy
in outputs/validation_policy.json. Dropout passes match the saved tables.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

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
    batch = _resnet_batch(square)
    seed_means = []
    seed_stds = []
    with torch.no_grad():
        for model in resnets:
            probs = []
            logits = []
            for _ in range(passes):
                logit = float(model(batch).view(-1)[0])
                logits.append(logit)
                probs.append(1.0 / (1.0 + np.exp(-logit)))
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


def _features(rgb: np.ndarray, mask: np.ndarray) -> dict | None:
    if int((mask > 0).sum()) < 10:
        return None
    return abcd.extract(rgb, mask)


def _explain(action: str, p_img: float, p_feat: float, score: float, values: dict, f_ref: float, passes: int) -> str:
    ordered = sorted(values, key=values.get)
    lines = [
        f"**{ACTION_WORDS[action]}.** This is the action with the smallest cost.",
        "",
        f"The image opinion is {p_img:.1%} melanoma. "
        f"The ABCD opinion is {p_feat:.1%} melanoma. "
        f"The decision uses their average, {(0.5 * (p_img + p_feat)):.1%}.",
        "",
        f"Free energy F is {score:.2f} nats. "
        f"The validation reference, the 90th percentile, is {f_ref:.2f} nats. "
        + (
            "This lesion sits above that reference, so the self-check is high."
            if score >= f_ref
            else "This lesion sits inside the usual validation range."
        ),
        "",
        "Costs are in units of one routine review of a benign lesion. "
        "A written report of a melanoma costs 100. A review of a melanoma costs 11. "
        "An urgent slot costs 3 either way. "
        f"λ is 0, the value frozen on validation, so F does not add an extra penalty on this screen. "
        f"The three costs are report {values['report']:.2f}, review {values['review']:.2f}, urgent {values['urgent']:.2f}. "
        f"The order is {', '.join(ordered)}.",
        "",
        f"The image opinion is the mean of five ResNet seeds, {passes} dropout passes each, "
        "the same count used for the saved tables. "
        "Temperature scaling, fit on the ISIC validation split only, is already applied.",
        "",
        "This is a course research screen. It is not a medical device and it does not diagnose melanoma.",
    ]
    return "\n".join(lines)


class Screen:
    def __init__(self):
        self.policy = _policy()
        self.device, self.unet, self.unet_blob, self.resnets, self.network = _load_models()
        self.temperature = float(self.policy["temperature"])
        self.f_ref = float(self.policy["f_ref"])
        self.lam = float(self.policy["policies"][0]["lambda"])

    def read(self, rgb: np.ndarray, passes: int = DEMO_PASSES) -> tuple[np.ndarray, str]:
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
        picture = _overlay(rgb, mask)
        features = _features(rgb, mask)
        if features is None:
            text = (
                "The U-Net outline is too small to measure ABCD, so there is no action.\n\n"
                "This is a course research screen. It is not a medical device and it does not diagnose melanoma."
            )
            return picture, text
        frame = pd.DataFrame([features])
        p_feat = float(self.network.predict_proba(frame)[0])
        surprise = float(self.network.surprise(frame)[0])
        p_img, ensemble_std, mc_std = _image_opinion(self.resnets, square, self.temperature, passes)
        score = float(free_energy.free_energy(p_img, p_feat, surprise))
        action = decide.choose_action(p_img, p_feat, score, self.lam)
        values = {name: float(np.asarray(column).reshape(-1)[0]) for name, column in decide.g_values(p_img, p_feat, score, self.lam).items()}
        badge = "High self-check" if score >= self.f_ref else "Usual range"
        header = (
            f"**Action: {ACTION_WORDS[str(action)]}**  \n"
            f"**Self-check: {badge}**  \n\n"
            f"Asymmetry {features['asymmetry']:.2f} · "
            f"border {features['border']:.2f} · "
            f"colours {int(features['colours'])} · "
            f"relative size {features['rel_size']:.2f}\n\n"
            f"Ensemble spread {ensemble_std:.3f} · dropout spread {mc_std:.3f}\n\n"
        )
        return picture, header + _explain(str(action), p_img, p_feat, score, values, self.f_ref, passes)


def main() -> None:
    import gradio as gr

    screen = Screen()
    example = None
    try:
        from . import data
        example = data.load_isic2017("val").iloc[0]["path"]
    except FileNotFoundError:
        example = None

    def run(image):
        try:
            return screen.read(image)
        except Exception as exc:
            return None, f"Could not read this photo: {exc}"

    with gr.Blocks(title="DermaReport") as demo:
        gr.Markdown(
            "# DermaReport\n"
            "Research screen for a dermoscopic photo. "
            "It is not a diagnosis and it must not be used to decide care."
        )
        with gr.Row():
            photo = gr.Image(type="numpy", label="Photo")
            overlay = gr.Image(type="numpy", label="U-Net outline")
        report = gr.Markdown()
        gr.Button("Read this lesion").click(run, inputs=photo, outputs=[overlay, report])
        if example:
            gr.Examples(examples=[[example]], inputs=photo)
    demo.launch()


if __name__ == "__main__":
    main()
