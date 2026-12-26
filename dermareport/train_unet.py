"""Train the lesion U-Net on ISIC 2017. Pick the checkpoint by validation Dice.

    python -m dermareport.train_unet                     # 15 epochs, full train + val
    python -m dermareport.train_unet --epochs 1 --limit 8 --no-masks   # laptop smoke test
    python -m dermareport.train_unet --predict-only      # write masks from unet_best.pt

On Kaggle or Colab, point the folders at the machine and run the same file:

    DERMA_DATA=/kaggle/working/datasets DERMA_OUT=/kaggle/working/outputs python -m dermareport.train_unet

Train split fits the weights. Validation Dice decides which epoch to keep.
The ISIC test split is only written out as masks; its Dice is not printed
and must not be used to change the model.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from . import data
from . import preprocess
from . import unet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_seed(worker_id: int) -> None:
    seed = config.SEED + worker_id
    random.seed(seed)
    np.random.seed(seed)


def _augment(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flips only. The same flip hits the photo and the mask."""
    if random.random() < 0.5:
        img = np.flip(img, axis=1)
        mask = np.flip(mask, axis=1)
    if random.random() < 0.5:
        img = np.flip(img, axis=0)
        mask = np.flip(mask, axis=0)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


class SegmentationDataset(torch.utils.data.Dataset):
    """ISIC photo + expert mask, ready for the U-Net (3, H, W) and (1, H, W)."""

    def __init__(self, df: pd.DataFrame, train: bool = False, size: int = config.IMG_SIZE):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.size = size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = data.read_rgb(row["path"])
        mask = data.read_mask(row["mask_path"])
        orig_h, orig_w = img.shape[:2]
        if mask.shape[:2] != (orig_h, orig_w):
            mask = np.array(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (orig_w, orig_h), Image.NEAREST
                )
            )
            mask = (mask > 127).astype(np.uint8)
        img, mask = preprocess.for_network(img, mask, size=self.size)
        if self.train:
            img, mask = _augment(img, mask)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float()
        return x, y, str(row["image_id"]), orig_h, orig_w


def load_split(split: str, limit: int) -> pd.DataFrame:
    df = data.load_isic2017(split)
    have = df["mask_path"].notna()
    dropped = int((~have).sum())
    if dropped:
        print(f"WARNING: {dropped} {split} images have no expert mask and are skipped")
    df = df.loc[have].reset_index(drop=True)
    if limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"No ISIC {split} images with masks.")
    return df


def make_loader(df: pd.DataFrame, train: bool, batch_size: int, workers: int, size: int) -> DataLoader:
    ds = SegmentationDataset(df, train=train, size=size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_worker_seed if workers else None,
    )


@torch.no_grad()
def mean_dice(model: unet.UNet, loader: DataLoader, device: torch.device) -> float:
    """Hard Dice, averaged so each image counts once."""
    model.eval()
    scores = []
    for batch in loader:
        x, y = batch[0].to(device), batch[1]
        pred = torch.sigmoid(model(x)) >= config.UNET_THRESHOLD
        pred = pred.cpu().numpy()
        true = y.numpy()
        for i in range(len(pred)):
            scores.append(unet.dice_score(pred[i, 0], true[i, 0]))
    return float(np.mean(scores))


@torch.no_grad()
def baseline_dice(loader: DataLoader) -> float:
    """Same val images, but the mask is 'dark pixels' instead of the U-Net."""
    scores = []
    for batch in loader:
        imgs = batch[0].numpy().transpose(0, 2, 3, 1)
        true = batch[1].numpy()
        for i in range(len(imgs)):
            pred = unet.dark_pixel_mask(imgs[i])
            scores.append(unet.dice_score(pred, true[i, 0]))
    return float(np.mean(scores))


def train_one_epoch(model, loader, opt, device) -> float:
    model.train()
    total, seen = 0.0, 0
    for batch in tqdm(loader, desc="train", leave=False):
        x = batch[0].to(device)
        y = batch[1].to(device)
        opt.zero_grad(set_to_none=True)
        loss = unet.bce_dice_loss(model(x), y)
        loss.backward()
        opt.step()
        total += float(loss.item()) * len(x)
        seen += len(x)
    return total / max(seen, 1)


def save_checkpoint(path: Path, model, epoch: int, val_dice: float, baseline: float, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "val_dice": val_dice,
            "baseline_dice": baseline,
            "img_size": args.size,
            "base": args.base,
            "threshold": config.UNET_THRESHOLD,
        },
        path,
    )


def fit(args, device, train_loader, val_loader, baseline: float) -> Path:
    model = unet.UNet(base=args.base).to(device)
    print(f"U-Net base={args.base}  parameters={unet.count_parameters(model):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt = config.OUT_DIR / "models" / "unet_best.pt"
    history = []
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device)
        score = mean_dice(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss, "val_dice": score})
        print(f"epoch {epoch:02d}  train_loss {loss:.4f}  val_dice {score:.4f}")
        if score > best:
            best = score
            save_checkpoint(ckpt, model, epoch, score, baseline, args)
            print(f"  saved {ckpt}  (val Dice {score:.4f})")
    hist_path = config.OUT_DIR / "models" / "unet_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"wrote {hist_path}")
    print(f"best val Dice {best:.4f}   dark-pixel baseline {baseline:.4f}")
    return ckpt


def load_model(path: Path, device: torch.device) -> tuple[unet.UNet, dict]:
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    model = unet.UNet(base=int(blob["base"]))
    model.load_state_dict(blob["model"])
    model.to(device).eval()
    return model, blob


@torch.no_grad()
def write_masks(model, loader, split: str, device: torch.device) -> None:
    """Save one 0/255 mask per image, at the original photo size."""
    out_dir = config.OUT_DIR / "masks_unet" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for batch in tqdm(loader, desc=f"masks {split}"):
        x = batch[0].to(device)
        pred = (torch.sigmoid(model(x)) >= config.UNET_THRESHOLD).cpu().numpy()
        ids, heights, widths = batch[2], batch[3], batch[4]
        for i, image_id in enumerate(ids):
            full = preprocess.mask_to_original(pred[i, 0], int(heights[i]), int(widths[i]))
            Image.fromarray(full * 255).save(out_dir / f"{image_id}.png")
    print(f"wrote {out_dir}")


def save_preview(model, loader, device, n: int = 4) -> None:
    """A few validation photos with the expert outline and the predicted one."""
    import matplotlib.pyplot as plt

    model.eval()
    x, y = next(iter(loader))[:2]
    x = x[:n].to(device)
    with torch.no_grad():
        pred = (torch.sigmoid(model(x)) >= config.UNET_THRESHOLD).cpu().numpy()
    imgs = x.cpu().numpy().transpose(0, 2, 3, 1)
    true = y.numpy()
    n = min(n, len(imgs))
    fig, axes = plt.subplots(n, 3, figsize=(8, 2.4 * n))
    if n == 1:
        axes = np.array([axes])
    titles = ("photo", "expert mask", "U-Net mask")
    for i in range(n):
        panels = (imgs[i], true[i, 0], pred[i, 0])
        for ax, panel, title in zip(axes[i], panels, titles):
            ax.imshow(panel if panel.ndim == 3 else panel, cmap=None if panel.ndim == 3 else "gray")
            ax.set_title(title if i == 0 else "")
            ax.axis("off")
    fig.tight_layout()
    path = config.OUT_DIR / "figures" / "unet_val_preview.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("wrote", path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the ISIC lesion U-Net.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--size", type=int, default=config.IMG_SIZE)
    p.add_argument("--base", type=int, default=config.UNET_BASE)
    p.add_argument("--limit", type=int, default=0, help="Use only this many images per split.")
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--no-masks", action="store_true", help="Skip writing predicted masks.")
    p.add_argument("--predict-only", action="store_true", help="Load unet_best.pt and write masks.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.size % 16 != 0:
        raise SystemExit("image size must be divisible by 16 (four pooling steps)")
    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers
    if workers < 0:
        workers = 2 if device.type == "cuda" else 0
    print("device", device)

    ckpt = config.OUT_DIR / "models" / "unet_best.pt"
    if not args.predict_only:
        train_df = load_split("train", args.limit)
        val_df = load_split("val", args.limit)
        train_loader = make_loader(train_df, True, args.batch_size, workers, args.size)
        val_loader = make_loader(val_df, False, args.batch_size, workers, args.size)
        baseline = baseline_dice(val_loader)
        print(f"dark-pixel baseline on val: Dice {baseline:.4f}  ({len(val_df)} images)")
        ckpt = fit(args, device, train_loader, val_loader, baseline)
        model, _blob = load_model(ckpt, device)
        save_preview(model, val_loader, device)
    else:
        model, _blob = load_model(ckpt, device)
        print(f"loaded {ckpt}  val Dice from training {_blob.get('val_dice')}")

    if args.no_masks:
        return
    for split in ("train", "val", "test"):
        try:
            df = load_split(split, args.limit)
        except FileNotFoundError as exc:
            print(exc)
            continue
        loader = make_loader(df, False, args.batch_size, workers, args.size)
        write_masks(model, loader, split, device)


if __name__ == "__main__":
    main()
