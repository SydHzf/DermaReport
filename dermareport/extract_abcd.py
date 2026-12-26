"""Run ABCD on ISIC expert masks. Not U-Net, not BCN.

    python -m dermareport.extract_abcd           # train + val + test
    python -m dermareport.extract_abcd val       # smoke test on 150 images
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from tqdm import tqdm

from . import abcd
from . import config
from . import data


def extract_split(split: str) -> pd.DataFrame:
    df = data.load_isic2017(split)
    rows = []
    skipped = 0
    for r in tqdm(df.itertuples(index=False), total=len(df), desc=f"ABCD {split}"):
        if not r.mask_path:
            skipped += 1
            continue
        img = data.read_rgb(r.path)
        mask = data.read_mask(r.mask_path)
        if mask.shape[:2] != img.shape[:2]:
            mask = np.array(
                Image.fromarray((mask * 255).astype(np.uint8)).resize(
                    (img.shape[1], img.shape[0]), Image.NEAREST
                )
            ) > 127
            mask = mask.astype(np.uint8)
        feats = abcd.extract(img, mask)
        rows.append(dict(image_id=r.image_id, split=split, label=int(r.label), **feats))
    if skipped:
        print(f"WARNING: {skipped} {split} images had no mask")
    return pd.DataFrame(rows)


def sanity_plots(table: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if "split" in table.columns and table["split"].notna().any():
        split_names = [str(s) for s in table["split"].dropna().unique()]
    else:
        split_names = ["all"]

    for split_name in split_names:
        plotted = table if split_name == "all" else table[table["split"].astype(str) == split_name]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for ax, col, title in (
            (axes[0], "border", f"Border irregularity ({split_name})"),
            (axes[1], "colours", f"Colour count ({split_name})"),
        ):
            for lab, name in ((1, "melanoma"), (0, "not melanoma")):
                part = plotted.loc[plotted["label"] == lab, col].dropna()
                ax.hist(part, bins=15, alpha=0.5, label=f"{name} ({split_name})")
            ax.set_xlabel(col)
            ax.set_title(title)
            ax.legend()
        fig.tight_layout()
        path = out_dir / f"abcd_sanity_{split_name}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print("wrote", path)


def main(splits):
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = [extract_split(s) for s in splits]
    table = pd.concat(parts, ignore_index=True)
    csv_path = config.OUT_DIR / "features_isic_expert.csv"
    table.to_csv(csv_path, index=False)
    print("wrote", csv_path, "rows", len(table))
    print(table.groupby(["split", "label"])[["asymmetry", "border", "colours", "rel_size"]].mean())
    sanity_plots(table, config.OUT_DIR / "figures")


if __name__ == "__main__":
    splits = sys.argv[1:] or ["train", "val", "test"]
    main(splits)
    # df = pd.read_csv('outputs/features_isic_expert.csv')
    # sanity_plots(df, config.OUT_DIR / "figures")