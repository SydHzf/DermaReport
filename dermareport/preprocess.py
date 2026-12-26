"""Image preparation shared by U-Net, ResNet, and ABCD colour counting.

Two operations, kept separate on purpose:

1. Shades of Gray — remove camera colour cast *before* counting colours.
2. Square pad then resize — networks want 224×224; stretching would warp
   the lesion, so we add empty border first, then scale uniformly.

ABCD geometry (asymmetry, border, relative size) must run on the *original*
mask, not the padded one. Padding would fake a smaller lesion (D) and a
more circular blob (B). See `pad_to_square` vs `abcd.py`.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from . import config

# p=6 is the setting Barata et al. used for dermoscopy colour constancy.
SHADES_P = 6


def shades_of_gray(rgb: np.ndarray, p: int = SHADES_P) -> np.ndarray:
    """Estimate one illuminant per channel and divide it out.

    For each channel c:  e_c = (mean(I_c^p))^(1/p)
    Then I'_c = I_c / e_c, scaled so the image stays in a similar brightness.

    p=1 is Grey-World (assume average colour is grey).
    p→∞ is max-RGB (assume a highlight is the light colour).
    p=6 is a compromise that works well on dermoscopy.
    """
    img = rgb.astype(np.float64)
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0, 1)
    eps = 1e-8
    illuminant = np.mean(img ** p, axis=(0, 1)) ** (1.0 / p)
    illuminant = np.maximum(illuminant, eps)
    # Keep overall brightness: divide by the mean illuminant, not by 1.
    illuminant = illuminant / (illuminant.mean() + eps)
    out = img / illuminant
    out = np.clip(out, 0, 1)
    return (out * 255.0).round().astype(np.uint8)


def pad_to_square(rgb: np.ndarray, mask: np.ndarray | None = None, fill: int = 0):
    """Pad the shorter side so the lesion is not stretched.

    Returns (rgb_square, mask_square_or_None). Mask is padded with 0.
    """
    h, w = rgb.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    canvas = np.full((side, side, 3), fill, dtype=rgb.dtype)
    canvas[top:top + h, left:left + w] = rgb
    if mask is None:
        return canvas, None
    m = np.zeros((side, side), dtype=mask.dtype)
    m[top:top + h, left:left + w] = mask
    return canvas, m


def resize_pair(rgb: np.ndarray, mask: np.ndarray | None, size: int = config.IMG_SIZE):
    """Resize. Bilinear for the photo, nearest-neighbour for the mask
    (so 0/1 stays 0/1 and edges do not become 0.4).
    """
    im = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    rgb_r = np.asarray(im)
    if mask is None:
        return rgb_r, None
    mk = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    mk = mk.resize((size, size), Image.NEAREST)
    return rgb_r, (np.asarray(mk) > 127).astype(np.uint8)


def mask_to_original(mask_net: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Undo pad-then-resize so a network mask matches the original photo.

    The network sees a square of IMG_SIZE. This resizes that mask back to the
    padded square, then crops the border that `pad_to_square` added.
    Nearest-neighbour keeps the mask binary.
    """
    side = max(orig_h, orig_w)
    top = (side - orig_h) // 2
    left = (side - orig_w) // 2
    mk = Image.fromarray((mask_net > 0).astype(np.uint8) * 255)
    mk = mk.resize((side, side), Image.NEAREST)
    big = (np.asarray(mk) > 127).astype(np.uint8)
    return big[top:top + orig_h, left:left + orig_w]


def for_network(rgb: np.ndarray, mask: np.ndarray | None = None,
                size: int = config.IMG_SIZE, color_constancy: bool = True):
    """Full path a CNN should see: colour-normalise → pad → 224×224."""
    img = shades_of_gray(rgb) if color_constancy else rgb
    img, mask = pad_to_square(img, mask)
    return resize_pair(img, mask, size)


if __name__ == "__main__":
    # Tiny self-check: a 2×4 red rectangle becomes 4×4, then 224×224.
    toy = np.zeros((2, 4, 3), dtype=np.uint8)
    toy[:, :] = (200, 20, 20)
    m = np.ones((2, 4), dtype=np.uint8)
    sq, mq = pad_to_square(toy, m)
    assert sq.shape[:2] == (4, 4) and mq.sum() == 8
    out, mo = for_network(toy, m, size=8)
    assert out.shape == (8, 8, 3) and mo.shape == (8, 8)
    print("preprocess self-check ok")
