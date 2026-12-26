"""ABCD-style measurements from a colour photo + binary lesion mask.

These are Opinion 2's inputs. They must be computable by a dermatologist
looking at the outline — not hidden CNN features.

A  Asymmetry  — reflect the mask about its principal axis; unmatched fraction.
B  Border     — perimeter / equal-area circle perimeter (1 = circle).
C  Colours    — how many of 6 dermoscopic colours cover ≥ 5% of the lesion.
D  Size       — lesion pixels / image pixels (no ruler on dermoscopy).

Geometry uses the ORIGINAL mask. Colour uses Shades-of-Gray RGB, still at
original resolution. Do not pad before D: extra border would shrink D.
"""
from __future__ import annotations

import cv2
import numpy as np

from .preprocess import SHADES_P, shades_of_gray

COLOR_FRAC = 0.05
# Named RGB prototypes (uint8). Converted to Lab so "near" means perceptual.
# These are engineering choices, not a medical colour atlas — say so in the report.
COLOR_RGB = {
    "white": (245, 245, 245),
    "red": (190, 40, 45),
    "light_brown": (185, 140, 85),
    "dark_brown": (95, 55, 25),
    "blue_grey": (75, 95, 125),
    "black": (20, 20, 20),
}


def _lab_prototypes() -> np.ndarray:
    rgb = np.array(list(COLOR_RGB.values()), dtype=np.uint8).reshape(1, -1, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    return lab


def relative_size(mask: np.ndarray) -> float:
    m = mask > 0
    if m.size == 0:
        return 0.0
    return float(m.sum()) / float(m.size)


# Pixel-step perimeter grows with photo resolution even for the same shape.
# ISIC test photos are often ~4000 px wide; train is often ~1000–3000.
# Measure the outline after shrinking the long side to this size.
BORDER_MAX_SIDE = 512


def border_irregularity(mask: np.ndarray, max_side: int = BORDER_MAX_SIDE) -> float:
    """P / (2 sqrt(pi A)). Circle → 1. Jagged → larger. Empty → nan.

    The mask is shrunk, then a small close/open removes the pixel staircase.
    Without that, a 4000 px photo scores a higher border than the same shape
    at 1000 px, which would fake a train/test difference.
    """
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    scale = max_side / max(h, w)
    if scale < 1:
        m = cv2.resize(m, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_NEAREST)
    kernel = np.ones((5, 5), np.uint8)
    smooth = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel)
    if smooth.sum() >= 0.5 * m.sum() and smooth.sum() >= 2:
        m = smooth
    area = float(m.sum())
    if area < 2:
        return float("nan")
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return float("nan")
    peri = float(sum(cv2.arcLength(c, True) for c in contours))
    return peri / (2.0 * np.sqrt(np.pi * area))


def asymmetry(mask: np.ndarray) -> float:
    """Unmatched area after reflecting across the principal axis, in [0, 1].

    0 = the two halves sit on top of each other. 1 = no overlap after the flip.
    """
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if xs.size < 10:
        return float("nan")
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)
    _, evecs = np.linalg.eigh(cov)
    axis = evecs[:, -1]  # largest variance = long axis
    angle = np.degrees(np.arctan2(axis[1], axis[0]))
    # Rotate so the principal axis is horizontal, then reflect across it (flipud).
    h, w = m.shape
    rot_m = cv2.getRotationMatrix2D((float(mean[0]), float(mean[1])), angle, 1.0)
    rot = cv2.warpAffine(m, rot_m, (w, h), flags=cv2.INTER_NEAREST)
    flipped = np.flipud(rot)
    union = np.logical_or(rot > 0, flipped > 0).sum()
    inter = np.logical_and(rot > 0, flipped > 0).sum()
    if union == 0:
        return float("nan")
    # Unmatched fraction of the union of original and reflection.
    return float(union - inter) / float(union)


def _lesion_rgb_corrected(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same Shades-of-Gray correction as the full image, on lesion pixels only.

    The illuminant still comes from the whole photo. Lab is a per-pixel
    conversion, so the colour counts match the full-image path.
    """
    scale = 255.0 if rgb.max() > 1.5 else 1.0
    eps = 1e-8
    illuminant = np.empty(3, dtype=np.float64)
    for channel in range(3):
        values = rgb[..., channel].astype(np.float64) / scale
        np.clip(values, 0.0, 1.0, out=values)
        illuminant[channel] = np.mean(values ** SHADES_P) ** (1.0 / SHADES_P)
    illuminant = np.maximum(illuminant, eps)
    illuminant = illuminant / (illuminant.mean() + eps)
    pixels = rgb[mask > 0].astype(np.float64) / scale
    np.clip(pixels, 0.0, 1.0, out=pixels)
    pixels = np.clip(pixels / illuminant, 0.0, 1.0)
    return (pixels * 255.0).round().astype(np.uint8)


def colour_count(rgb: np.ndarray, mask: np.ndarray, min_frac: float = COLOR_FRAC) -> int:
    """How many of the 6 prototypes cover at least `min_frac` of the lesion."""
    m = mask > 0
    if m.sum() < 10:
        return 0
    pixels = _lesion_rgb_corrected(rgb, mask).reshape(1, -1, 3)
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    proto = _lab_prototypes()
    # Squared distance has the same nearest prototype as the Euclidean one.
    # Blocks keep a 30-megapixel lesion from building one giant distance table.
    counts = np.zeros(len(proto), dtype=np.int64)
    proto_ss = np.sum(proto * proto, axis=1)
    step = 250_000
    for start in range(0, lab.shape[0], step):
        pix = lab[start:start + step]
        squared = np.sum(pix * pix, axis=1, keepdims=True) + proto_ss - 2.0 * (pix @ proto.T)
        counts += np.bincount(np.argmin(squared, axis=1), minlength=len(proto))
    fracs = counts / lab.shape[0]
    return int((fracs >= min_frac).sum())


def extract(rgb: np.ndarray, mask: np.ndarray) -> dict:
    """Four numbers for one image. Mask must match rgb height/width."""
    if mask is None or mask.shape[:2] != rgb.shape[:2]:
        raise ValueError("mask must be the same H×W as the image")
    return dict(
        asymmetry=asymmetry(mask),
        border=border_irregularity(mask),
        colours=colour_count(rgb, mask),
        rel_size=relative_size(mask),
    )


if __name__ == "__main__":
    # Circle of area ~πr² should have B≈1 and A≈0.
    s = 201
    yy, xx = np.ogrid[:s, :s]
    c = (s - 1) / 2
    circle = ((xx - c) ** 2 + (yy - c) ** 2) <= (s * 0.3) ** 2
    rgb = np.full((s, s, 3), 80, dtype=np.uint8)
    rgb[circle] = (40, 20, 10)
    f = extract(rgb, circle.astype(np.uint8))
    print("circle", {k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()})
    assert f["border"] < 1.15, f"circle should be near 1, got {f['border']}"
    assert f["asymmetry"] < 0.15, f"circle should be symmetric, got {f['asymmetry']}"
    print("abcd self-check ok")
