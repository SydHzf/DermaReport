"""Geometry checks on synthetic shapes — no real photos needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dermareport import abcd
from dermareport import preprocess


def test_pad_does_not_stretch():
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    mask = np.ones((2, 4), dtype=np.uint8)
    sq, mq = preprocess.pad_to_square(img, mask)
    assert sq.shape[:2] == (4, 4)
    assert mq.sum() == 8


def test_circle_is_round_and_symmetric():
    s = 151
    yy, xx = np.ogrid[:s, :s]
    c = (s - 1) / 2
    circle = ((xx - c) ** 2 + (yy - c) ** 2) <= (s * 0.28) ** 2
    rgb = np.zeros((s, s, 3), dtype=np.uint8)
    rgb[circle] = (50, 30, 15)
    f = abcd.extract(rgb, circle.astype(np.uint8))
    assert f["border"] < 1.2
    assert f["asymmetry"] < 0.2
    assert 0 < f["rel_size"] < 0.5


def test_relative_size_uses_full_image():
    m = np.zeros((10, 10), dtype=np.uint8)
    m[:5, :5] = 1
    assert abs(abcd.relative_size(m) - 0.25) < 1e-9


if __name__ == "__main__":
    test_pad_does_not_stretch()
    test_circle_is_round_and_symmetric()
    test_relative_size_uses_full_image()
    print("abcd tests passed")
