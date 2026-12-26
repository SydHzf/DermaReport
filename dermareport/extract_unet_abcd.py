"""ABCD on U-Net masks, then Opinion 2 from the training network.

The network in outputs/bn_model.json stays as it was fit: ISIC train,
expert outlines. This script only applies it. Validation, ISIC test, and
BCN all use the U-Net mask, because BCN has no expert outline and the
validation threshold has to see the same kind of features as the test sets.

    python -m dermareport.extract_unet_abcd

A restart skips image ids already written to outputs/features_unet.csv.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from . import abcd
from . import bn
from . import config
from . import data

FEATURE_COLUMNS = ["image_id", "split", "label", "asymmetry", "border", "colours", "rel_size"]


def _mask_path(split: str, image_id: str) -> Path:
    folder = "bcn" if split == "external" else split
    return config.OUT_DIR / "masks_unet" / folder / f"{image_id}.png"


def _frames() -> list[pd.DataFrame]:
    val = data.load_isic2017("val")
    test = data.load_isic2017("test")
    external = data.load_bcn20000()
    return [val, test, external]


def _one(job: tuple) -> dict:
    image_id, split, label, path = job
    image = data.read_rgb(path)
    mask_file = _mask_path(split, image_id)
    if not mask_file.exists():
        raise FileNotFoundError(mask_file)
    mask = data.read_mask(str(mask_file))
    if mask.shape[:2] != image.shape[:2]:
        mask = Image.fromarray((mask * 255).astype(np.uint8)).resize(
            (image.shape[1], image.shape[0]), Image.NEAREST
        )
        mask = (np.asarray(mask) > 127).astype(np.uint8)
    features = abcd.extract(image, mask)
    return dict(image_id=image_id, split=split, label=int(label), **features)


def extract_features(path: Path) -> pd.DataFrame:
    done = set()
    if path.exists():
        previous = pd.read_csv(path)
        done = set(previous["image_id"].astype(str))
    else:
        previous = pd.DataFrame(columns=FEATURE_COLUMNS)
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    pending = []
    for frame in _frames():
        for row in frame.itertuples(index=False):
            if str(row.image_id) in done:
                continue
            pending.append((str(row.image_id), str(row.split), int(row.label), str(row.path)))
    # Two processes. Each outline is independent, and the measurements stay
    # the same function as the expert-mask features the network was fit on.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for features in tqdm(pool.map(_one, pending, chunksize=4), total=len(pending), desc="ABCD unet"):
            rows.append(features)
            if len(rows) % 25 == 0:
                pd.concat([previous, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
    table = pd.concat([previous, pd.DataFrame(rows)], ignore_index=True)
    table = table.drop_duplicates("image_id", keep="last")
    table.to_csv(path, index=False)
    print(f"wrote {path}  rows {len(table)}")
    return table


def score_features(table: pd.DataFrame, path: Path) -> None:
    """Apply the saved training network. Do not fit new cut points."""
    model = bn.load(config.OUT_DIR / "bn_model.json")
    usable = table.dropna(subset=["asymmetry", "border", "colours", "rel_size"]).copy()
    dropped = len(table) - len(usable)
    if dropped:
        print(f"WARNING: {dropped} rows had an empty outline and were not scored")
    usable["p_feat"] = model.predict_proba(usable)
    usable["surprise"] = model.surprise(usable)
    usable.to_csv(path, index=False)
    print(f"wrote {path}  rows {len(usable)}")
    for split, part in usable.groupby("split"):
        print(f"  {split}  n {len(part)}  mean surprise {part['surprise'].mean():.3f}")


def main() -> None:
    feature_path = config.OUT_DIR / "features_unet.csv"
    scored_path = config.OUT_DIR / "bn_unet.csv"
    table = extract_features(feature_path)
    score_features(table, scored_path)


if __name__ == "__main__":
    main()
