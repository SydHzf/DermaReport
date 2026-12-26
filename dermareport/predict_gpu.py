"""GPU inference for the DermaReport handoff. This file does not train.

Run it on a machine with an NVIDIA GPU:

    python -m dermareport.predict_gpu

It scores ISIC 2017 validation and test, then the frozen BCN20000 subset.
Temperature is fit on ISIC validation only and copied onto the BCN file.
Nothing in this script reads BCN scores to change a setting.

Each stage appends an event to docs/RUN_LOG.md. The assistant running this job
fills in the comment line for that event before sending the results back.
"""
from __future__ import annotations

import argparse
from datetime import datetime

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from . import config
from . import data
from . import preprocess
from . import train_resnet
from . import train_unet


def event(title: str, detail: str) -> None:
    """Append one factual event. The comment line is filled in by the operator."""
    path = config.ROOT / "docs" / "RUN_LOG.md"
    stamp = datetime.now().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n### {title}\n")
        handle.write(f"- when: {stamp}\n")
        handle.write(f"- detail: {detail}\n")
        handle.write("- comment:\n")
    print(f"EVENT {title}: {detail}", flush=True)


def require_checkpoints() -> None:
    missing = [train_resnet.seed_path(seed) for seed in config.ENSEMBLE_SEEDS]
    missing = [path for path in missing if not path.exists()]
    unet_path = config.OUT_DIR / "models" / "unet_best.pt"
    if not unet_path.exists():
        missing.append(unet_path)
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise SystemExit(f"Missing weight file: {names}")


def ensure_isic(split: str):
    try:
        return data.load_isic2017(split)
    except FileNotFoundError:
        event(f"download ISIC {split}", "images were not on disk, so download_isic2017 is starting")
        data.download_isic2017((split,))
        return data.load_isic2017(split)


def npz_count(path, split: str | None = None) -> int:
    if not path.exists():
        return 0
    blob = np.load(path, allow_pickle=False)
    if split is None:
        return int(len(blob["image_id"]))
    names = blob["split"].astype(str)
    return int((names == split).sum())


def save_split(path, pred: dict, temperature: float, seeds) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        image_id=pred["image_id"],
        split=np.full(len(pred["label"]), "external"),
        label=pred["label"],
        logit=pred["logit"],
        seed_logit=pred["seed_logit"],
        ensemble_std=pred["ensemble_std"],
        mc_std=pred["mc_std"],
        temperature=np.array(temperature),
        seeds=np.array(seeds),
    )


class PhotoDataset(torch.utils.data.Dataset):
    """Photo only. BCN has no expert outline, and the mask step does not need one."""

    def __init__(self, frame, size: int):
        self.frame = frame.reset_index(drop=True)
        self.size = size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int):
        row = self.frame.iloc[i]
        img = data.read_rgb(row["path"])
        orig_h, orig_w = img.shape[:2]
        img, _mask = preprocess.for_network(img, None, size=self.size)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, str(row["image_id"]), orig_h, orig_w


def write_predicted_masks(model, frame, split: str, device, batch_size: int, workers: int, size: int) -> None:
    out_dir = config.OUT_DIR / "masks_unet" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    present = list(out_dir.glob("*.png"))
    if len(present) == len(frame):
        event(f"U-Net masks {split}", f"already complete, {len(present)} png files in {out_dir}")
        return
    loader = DataLoader(
        PhotoDataset(frame, size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    written = 0
    with torch.no_grad():
        for x, image_ids, heights, widths in loader:
            pred = (torch.sigmoid(model(x.to(device))) >= config.UNET_THRESHOLD).cpu().numpy()
            for i, image_id in enumerate(image_ids):
                full = preprocess.mask_to_original(pred[i, 0], int(heights[i]), int(widths[i]))
                Image.fromarray((full * 255).astype(np.uint8)).save(out_dir / f"{image_id}.png")
                written += 1
    event(f"U-Net masks {split}", f"wrote {written} masks to {out_dir}")


def run_isic(args, device) -> float:
    out = config.OUT_DIR / "predictions_isic.npz"
    val_n = len(ensure_isic("val"))
    test_n = len(ensure_isic("test"))
    if npz_count(out, "val") == val_n and npz_count(out, "test") == test_n:
        temperature = float(np.load(out)["temperature"])
        event("ISIC predictions", f"already complete at {out}, temperature {temperature:.3f}")
        return temperature
    event("ISIC predictions", f"starting val {val_n} and test {test_n}, batch {args.batch_size}")
    train_resnet.calibrate_and_save(args, device)
    temperature = float(np.load(out)["temperature"])
    event("ISIC predictions", f"wrote {out}, temperature {temperature:.3f}, val {val_n}, test {test_n}")
    return temperature


def load_bcn_or_none():
    try:
        return data.load_bcn20000()
    except FileNotFoundError:
        return None


def run_bcn(args, device, temperature: float) -> None:
    out = config.OUT_DIR / "predictions_bcn.npz"
    frame = load_bcn_or_none()
    if frame is not None and npz_count(out) == len(frame):
        event("BCN predictions", f"already complete at {out}, {len(frame)} rows")
        return
    event("download BCN", "starting download_bcn20000 for the frozen 2000-image subset, seed 42")
    data.download_bcn20000()
    frame = data.load_bcn20000()
    if npz_count(out) == len(frame):
        event("BCN predictions", f"already complete at {out}, {len(frame)} rows")
        return
    event("BCN overlap check", "comparing BCN ids and file hashes with ISIC train, val, and test")
    ensure_isic("train")
    for split in ("train", "val", "test"):
        data.check_no_overlap(data.load_isic2017(split), frame)
    event("BCN overlap check", "overlap is 0 on train, val, and test")
    event("BCN predictions", f"starting {len(frame)} images, temperature kept at {temperature:.3f}")
    models = [train_resnet.load_seed(train_resnet.seed_path(seed), device) for seed in args.seeds]
    pred = train_resnet.predict_split(models, frame, args, device, "bcn")
    save_split(out, pred, temperature, args.seeds)
    event("BCN predictions", f"wrote {out}, {len(frame)} rows, temperature {temperature:.3f}")


def run_masks(args, device) -> None:
    ckpt = config.OUT_DIR / "models" / "unet_best.pt"
    model, blob = train_unet.load_model(ckpt, device)
    event("U-Net load", f"loaded {ckpt}, val Dice stored in the file {blob.get('val_dice')}")
    test_df = ensure_isic("test")
    write_predicted_masks(model, test_df, "test", device, args.batch_size, args.workers, args.size)
    bcn_df = data.load_bcn20000()
    write_predicted_masks(model, bcn_df, "bcn", device, args.batch_size, args.workers, args.size)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score ISIC and BCN on an NVIDIA GPU. Does not train.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--allow-cpu", action="store_true", help="Do not use. CPU inference is the job this handoff avoids.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(config.ENSEMBLE_SEEDS))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.allow_cpu:
        device = torch.device("cpu")
    else:
        event("error", "CUDA is not available. Stopped before any download or scoring.")
        raise SystemExit("No NVIDIA GPU is visible. Do not pass --allow-cpu. Install the CUDA build of PyTorch and check nvidia-smi.")
    if list(args.seeds) != list(config.ENSEMBLE_SEEDS):
        raise SystemExit(f"Seeds must stay {list(config.ENSEMBLE_SEEDS)}.")
    if args.size != config.IMG_SIZE:
        raise SystemExit(f"Image size must stay {config.IMG_SIZE}.")
    require_checkpoints()
    try:
        event("start", f"device {device}, batch {args.batch_size}, workers {args.workers}")
        temperature = run_isic(args, device)
        run_bcn(args, device, temperature)
        run_masks(args, device)
        event("finished", "ISIC npz, BCN npz, and U-Net masks are ready to send back")
    except Exception as exc:
        event("error", f"{type(exc).__name__}: {exc}")
        raise
    print("Fill every '- comment:' line in docs/RUN_LOG.md before you pack the results.", flush=True)


if __name__ == "__main__":
    main()
