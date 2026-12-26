"""U-Net shape, Dice, and the dark-pixel baseline. No real photos, no GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dermareport import preprocess


def test_dice_matches_and_misses():
    from dermareport import unet

    lesion = np.zeros((8, 8), dtype=np.uint8)
    lesion[2:6, 2:6] = 1
    assert abs(unet.dice_score(lesion, lesion) - 1.0) < 1e-6
    assert unet.dice_score(lesion, 1 - lesion) < 1e-6
    empty = np.zeros_like(lesion)
    assert abs(unet.dice_score(empty, empty) - 1.0) < 1e-6


def test_dark_pixels_find_a_circle():
    from dermareport import unet

    s = 64
    yy, xx = np.ogrid[:s, :s]
    circle = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 18 ** 2
    rgb = np.full((s, s, 3), 180, dtype=np.uint8)
    rgb[circle] = 30
    pred = unet.dark_pixel_mask(rgb, percentile=20)
    assert unet.dice_score(pred, circle) > 0.9


def test_mask_roundtrip_keeps_the_lesion():
    from dermareport import unet

    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[2:8, 4:16] = 1
    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    _img, small = preprocess.for_network(rgb, mask, size=32, color_constancy=False)
    back = preprocess.mask_to_original(small, 10, 20)
    assert back.shape == (10, 20)
    assert unet.dice_score(back, mask) > 0.9


def test_unet_output_matches_input_size():
    import torch
    from dermareport import unet

    model = unet.UNet(base=4)
    model.eval()
    x = torch.zeros(2, 3, 64, 64)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, 1, 64, 64)


def test_loss_falls_on_a_blob():
    import torch
    from dermareport import unet

    torch.manual_seed(0)
    s = 32
    yy = torch.arange(s).view(-1, 1)
    xx = torch.arange(s).view(1, -1)
    circle = (xx - 16) ** 2 + (yy - 16) ** 2 <= 8 ** 2
    x = torch.full((4, 3, s, s), 0.8)
    x[:, :, circle] = 0.1
    y = circle.float().view(1, 1, s, s).repeat(4, 1, 1, 1)
    model = unet.UNet(base=4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = unet.bce_dice_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0]


if __name__ == "__main__":
    try:
        import torch  # noqa: F401
    except ImportError:
        print("skip: torch is not installed")
        raise SystemExit(0)
    test_dice_matches_and_misses()
    test_dark_pixels_find_a_circle()
    test_mask_roundtrip_keeps_the_lesion()
    test_unet_output_matches_input_size()
    test_loss_falls_on_a_blob()
    print("unet tests passed")
