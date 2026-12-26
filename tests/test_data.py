"""Builds a tiny FAKE copy of each dataset layout and checks the loaders.
Run:  python tests/test_data.py
Proves the code logic works; it says nothing about real data."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image

from dermareport import config
from dermareport import data


def _img(path, size=(40, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.randint(0, 255, (*size[::-1], 3), dtype=np.uint8)).save(path)


def test_isic(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    spec = config.ISIC2017["val"]
    ids = [f"ISIC_{i:07d}" for i in range(6)]
    for iid in ids:
        _img(root / spec["images"] / f"{iid}.jpg")
        _img(root / spec["images"] / f"{iid}_superpixels.png")  # must be ignored
        _img(root / spec["masks"] / f"{iid}_segmentation.png")
    pd.DataFrame({
        "image_id": ids,
        "melanoma": [1, 0, 0, 1, 0, 0],
        "seborrheic_keratosis": [0, 0, 1, 0, 0, 0],
    }).to_csv(root / spec["labels"], index=False)
    df = data.load_isic2017("val", root)
    assert len(df) == 6 and df["label"].sum() == 2 and df["mask_path"].notna().all()
    ds = data.DermDataset(df, load_mask=True)
    img, mask, y = ds[0]
    assert img.shape == (30, 40, 3) and mask.shape == (30, 40) and y == 1
    return root, df


def test_ph2():
    root = Path(tempfile.mkdtemp())
    rows = []
    for i in range(10):
        iid = f"IMD{i:03d}"
        _img(root / iid / f"{iid}_Dermoscopic_Image" / f"{iid}.bmp")
        _img(root / iid / f"{iid}_lesion" / f"{iid}_lesion.bmp")
        rows.append((iid, ["common nevus", "atypical nevus", "melanoma"][i % 3]))
    pd.DataFrame(rows, columns=["image_id", "diagnosis"]).to_csv(root / "labels.csv", index=False)
    df = data.load_ph2(root)
    assert len(df) == 10 and df["label"].sum() == 3 and df["mask_path"].notna().all()
    return df


def test_bcn():
    root = Path(tempfile.mkdtemp())
    ids = [f"ISIC_{i:07d}" for i in range(100, 108)]
    for iid in ids:
        _img(root / f"{iid}.jpg")
    pd.DataFrame({
        "isic_id": ids,
        "diagnosis": ["Melanoma", "Nevus"] * 4,
    }).to_csv(root / "metadata.csv", index=False)
    df = data.load_bcn20000(root, max_images=5)
    assert len(df) == 5 and df["mask_path"].isna().all() and set(df["label"]) <= {0, 1}
    assert int(df["label"].sum()) == 4  # all melanomas fit in the budget, then 1 nevus
    return df


def test_overlap():
    _, isic = test_isic()
    bcn = test_bcn()
    assert data.check_no_overlap(isic, bcn) == 0
    clash = bcn.copy()
    clash.loc[0, "image_id"] = isic.loc[0, "image_id"]
    try:
        data.check_no_overlap(isic, clash, by_hash=False)
        raise AssertionError("overlap not detected")
    except ValueError:
        pass


if __name__ == "__main__":
    test_isic()
    test_ph2()
    test_bcn()
    test_overlap()
    print("all data tests passed")
