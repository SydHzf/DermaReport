"""Train five ResNet18 seeds, then calibrate the ensemble on ISIC validation.

    python -m dermareport.train_resnet                  # seeds 42..46, 15 epochs
    python -m dermareport.train_resnet --seeds 42       # one seed
    python -m dermareport.train_resnet --predict-only   # temperature + predictions from saved weights

A seed checkpoint stores the best weights and the last finished epoch.
Running the script again continues at the next epoch, and skips a seed
that already reached the last epoch. Temperature is then fit on the
validation split and outputs/predictions_isic.npz is rewritten.

Val AUC and ECE are printed. Test scores are saved and not printed.
Each Monte Carlo pass is written under outputs/predict_cache/, so a
restart continues at the next pass instead of repeating finished models.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import classifier
from . import config
from . import data
from . import preprocess


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment(img: np.ndarray) -> np.ndarray:
    if random.random() < 0.5:
        img = np.flip(img, axis=1)
    if random.random() < 0.5:
        img = np.flip(img, axis=0)
    return np.ascontiguousarray(img)


class MelanomaDataset(torch.utils.data.Dataset):
    """Same photo preparation as the U-Net. The label is melanoma, not a mask."""

    def __init__(self, df: pd.DataFrame, train: bool = False, size: int = config.IMG_SIZE):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.size = size
        self.mean = torch.tensor(classifier.IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(classifier.IMAGENET_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = data.read_rgb(row["path"])
        img, _mask = preprocess.for_network(img, None, size=self.size)
        if self.train:
            img = _augment(img)
        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y, str(row["image_id"])


def make_loader(df, train, batch_size, workers, size) -> DataLoader:
    return DataLoader(
        MelanomaDataset(df, train=train, size=size),
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def seed_path(seed: int) -> Path:
    return config.OUT_DIR / "models" / f"resnet18_seed{seed}.pt"


def train_one_epoch(model, loader, opt, device, pos_weight) -> float:
    model.train()
    total, seen = 0.0, 0
    weight = torch.tensor([pos_weight], device=device)
    for x, y, _ids in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x).view(-1), y, pos_weight=weight)
        loss.backward()
        opt.step()
        total += float(loss.item()) * len(x)
        seen += len(x)
    return total / max(seen, 1)


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One deterministic pass. Dropout is off. Used to pick the best epoch."""
    model.eval()
    logits, labels, ids = [], [], []
    for x, y, image_ids in loader:
        out = model(x.to(device)).view(-1).cpu().numpy()
        logits.append(out)
        labels.append(y.numpy())
        ids.extend(image_ids)
    return np.concatenate(logits), np.concatenate(labels), ids


def _read_checkpoint(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _save_seed(path, state, seed, best_epoch, best_auc, last_epoch, dropout, pretrained, img_size):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": state,
            "seed": seed,
            "epoch": best_epoch,
            "last_epoch": last_epoch,
            "val_auc": best_auc,
            "dropout": dropout,
            "pretrained": pretrained,
            "img_size": img_size,
        },
        path,
    )


def train_seed(seed: int, train_df, val_df, args, device, pos_weight) -> Path:
    path = seed_path(seed)
    start_epoch = 1
    best_auc = -1.0
    best_epoch = 0
    best_state = None
    dropout = config.MC_DROPOUT_P
    pretrained = not args.scratch
    if path.exists() and not args.retrain:
        blob = _read_checkpoint(path, device)
        best_epoch = int(blob["epoch"])
        best_auc = float(blob["val_auc"])
        last_epoch = int(blob.get("last_epoch", blob["epoch"]))
        dropout = float(blob["dropout"])
        pretrained = bool(blob.get("pretrained", True))
        if last_epoch >= args.epochs:
            print(f"seed {seed} already finished epoch {last_epoch}  best val AUC {best_auc:.4f}")
            return path
        model = classifier.build_resnet(dropout=dropout, pretrained=False)
        model.load_state_dict(blob["model"])
        model.to(device)
        best_state = blob["model"]
        start_epoch = last_epoch + 1
        print(f"seed {seed} continuing at epoch {start_epoch}  best epoch {best_epoch}  val AUC {best_auc:.4f}")
    else:
        seed_everything(seed)
        model = classifier.build_resnet(dropout=dropout, pretrained=pretrained)
        model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_loader = make_loader(train_df, True, args.batch_size, args.workers, args.size)
    val_loader = make_loader(val_df, False, args.batch_size, args.workers, args.size)
    for epoch in range(start_epoch, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device, pos_weight)
        logits, labels, _ids = collect_logits(model, val_loader, device)
        auc = classifier.roc_auc(labels, 1 / (1 + np.exp(-logits)))
        print(f"seed {seed}  epoch {epoch:02d}  train_loss {loss:.4f}  val_auc {auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  new best {path}  (val AUC {auc:.4f})")
        _save_seed(path, best_state, seed, best_epoch, best_auc, epoch, dropout, pretrained, args.size)
    print(f"seed {seed} best epoch {best_epoch}  val AUC {best_auc:.4f}")
    return path


def load_seed(path: Path, device) -> torch.nn.Module:
    try:
        blob = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=device)
    model = classifier.build_resnet(dropout=float(blob["dropout"]), pretrained=False)
    model.load_state_dict(blob["model"])
    model.to(device)
    return model


def _pass_cache(split: str, seed: int) -> Path:
    return config.OUT_DIR / "predict_cache" / split / f"seed{seed}.npz"


def _load_pass_cache(path: Path):
    blob = np.load(path, allow_pickle=False)
    loaded = (
        int(blob["n_passes"]),
        np.array(blob["sum_logit"], dtype=np.float64, copy=True),
        np.array(blob["sum_prob"], dtype=np.float64, copy=True),
        np.array(blob["sum_sq"], dtype=np.float64, copy=True),
        np.array(blob["labels"], copy=True),
        np.array(blob["ids"].astype(str), copy=True),
    )
    blob.close()
    return loaded


def _store_pass_cache(path: Path, n_passes, sum_logit, sum_prob, sum_sq, labels, ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        n_passes=np.int32(n_passes),
        sum_logit=sum_logit,
        sum_prob=sum_prob,
        sum_sq=sum_sq,
        labels=np.asarray(labels),
        ids=np.asarray(ids, dtype=str),
    )


@torch.no_grad()
def mc_logits(model, loader, device, passes: int, cache: Path | None = None):
    """Mean logit over stochastic passes, plus the std of the pass probabilities.

    A cache file keeps the running sums. A restart adds the missing passes
    onto those sums, so finished passes are not repeated.
    """
    classifier.mc_dropout_on(model)
    start = 0
    sum_logit = None
    sum_prob = None
    sum_sq = None
    labels = None
    ids = None
    if cache is not None and cache.exists():
        start, sum_logit, sum_prob, sum_sq, labels, ids = _load_pass_cache(cache)
        if start >= passes:
            print(f"    cached {passes} passes", flush=True)
        else:
            print(f"    continuing at pass {start + 1}/{passes}", flush=True)
    for done in range(start, passes):
        logits, these_labels, these_ids = collect_logits_dropout(model, loader, device)
        these_ids = np.asarray(these_ids, dtype=str)
        prob = 1 / (1 + np.exp(-logits))
        if sum_logit is None:
            sum_logit = logits.astype(np.float64)
            sum_prob = prob.astype(np.float64)
            sum_sq = prob.astype(np.float64) ** 2
            labels = these_labels
            ids = these_ids
        else:
            if not np.array_equal(these_ids, np.asarray(ids, dtype=str)):
                raise RuntimeError(f"image order changed for {cache}; delete that cache file")
            sum_logit = sum_logit + logits
            sum_prob = sum_prob + prob
            sum_sq = sum_sq + prob ** 2
        if cache is not None:
            _store_pass_cache(cache, done + 1, sum_logit, sum_prob, sum_sq, labels, ids)
        print(f"    pass {done + 1}/{passes}", flush=True)
    mean_logit = sum_logit / passes
    variance = np.maximum(sum_sq / passes - (sum_prob / passes) ** 2, 0.0)
    return mean_logit, np.sqrt(variance), labels, ids


@torch.no_grad()
def collect_logits_dropout(model, loader, device):
    """Forward pass that does not switch Dropout back to eval."""
    logits, labels, ids = [], [], []
    for x, y, image_ids in loader:
        out = model(x.to(device)).view(-1).cpu().numpy()
        logits.append(out)
        labels.append(y.numpy())
        ids.extend(image_ids)
    return np.concatenate(logits), np.concatenate(labels), ids


def predict_split(models, df, args, device, split: str) -> dict:
    loader = make_loader(df, False, args.batch_size, args.workers, args.size)
    per_seed = []
    per_std = []
    labels = ids = None
    print(f"predict {split}  {len(df)} images  {len(models)} models  {config.MC_DROPOUT_PASSES} dropout passes", flush=True)
    for i, (seed, model) in enumerate(zip(args.seeds, models), start=1):
        print(f"  model {i}/{len(models)}  seed {seed}", flush=True)
        mean_logit, std, labels, ids = mc_logits(
            model, loader, device, config.MC_DROPOUT_PASSES, cache=_pass_cache(split, seed),
        )
        per_seed.append(mean_logit)
        per_std.append(std)
    seed_logits = np.stack(per_seed, axis=1)
    ensemble_logit = seed_logits.mean(axis=1)
    seed_prob = 1 / (1 + np.exp(-seed_logits))
    ensemble_std = seed_prob.std(axis=1)
    mc_std = np.mean(per_std, axis=0)
    order = np.argsort(ids)
    # The loader does not shuffle, so ids follow df order. Sort anyway so
    # the saved rows are matched by image id, not by a loader accident.
    return {
        "image_id": np.asarray(ids, dtype=str)[order],
        "label": np.asarray(labels)[order],
        "logit": ensemble_logit[order],
        "seed_logit": seed_logits[order],
        "ensemble_std": ensemble_std[order],
        "mc_std": mc_std[order],
    }


def report_val(logits, labels, temperature: float) -> None:
    raw = 1 / (1 + np.exp(-logits))
    calibrated = 1 / (1 + np.exp(-logits / temperature))
    print(f"temperature {temperature:.3f}")
    print(f"val AUC  raw {classifier.roc_auc(labels, raw):.4f}"
          f"   calibrated {classifier.roc_auc(labels, calibrated):.4f}")
    print(f"val ECE  raw {classifier.expected_calibration_error(raw, labels):.4f}"
          f"   calibrated {classifier.expected_calibration_error(calibrated, labels):.4f}")
    print(f"val NLL  raw {classifier.nll_at_temperature(logits, labels, 1.0):.4f}"
          f"   calibrated {classifier.nll_at_temperature(logits, labels, temperature):.4f}")


def calibrate_and_save(args, device) -> None:
    seeds = args.seeds
    models = [load_seed(seed_path(s), device) for s in seeds]
    val_df = data.load_isic2017("val")
    val = predict_split(models, val_df, args, device, "val")
    temperature = classifier.fit_temperature(val["logit"], val["label"])
    report_val(val["logit"], val["label"], temperature)

    # Test is the split H1 needs. The training images are not used to fit
    # temperature or the referral threshold, and scoring them is most of the
    # remaining time, so they are left out of this file.
    print("train split not scored", flush=True)
    test_df = data.load_isic2017("test")
    test = predict_split(models, test_df, args, device, "test")
    ordered = [val, test]
    split_names = [
        np.full(len(val["label"]), "val"),
        np.full(len(test["label"]), "test"),
    ]
    out = config.OUT_DIR / "predictions_isic.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        image_id=np.concatenate([p["image_id"] for p in ordered]),
        split=np.concatenate(split_names),
        label=np.concatenate([p["label"] for p in ordered]),
        logit=np.concatenate([p["logit"] for p in ordered]),
        seed_logit=np.concatenate([p["seed_logit"] for p in ordered]),
        ensemble_std=np.concatenate([p["ensemble_std"] for p in ordered]),
        mc_std=np.concatenate([p["mc_std"] for p in ordered]),
        temperature=np.array(temperature),
        seeds=np.array(seeds),
    )
    print("wrote", out)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the ISIC ResNet18 ensemble.")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.LR)
    p.add_argument("--size", type=int, default=config.IMG_SIZE)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seeds", type=int, nargs="+", default=list(config.ENSEMBLE_SEEDS))
    p.add_argument("--scratch", action="store_true", help="Do not load ImageNet weights.")
    p.add_argument("--retrain", action="store_true", help="Train a seed even if its file exists.")
    p.add_argument("--predict-only", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = os.cpu_count() or 1
        torch.set_num_threads(threads)
        print(f"cpu threads {threads}", flush=True)
    print("device", device, "seeds", args.seeds)
    if not args.predict_only:
        train_df = data.load_isic2017("train")
        val_df = data.load_isic2017("val")
        n_pos = float((train_df["label"] == 1).sum())
        n_neg = float((train_df["label"] == 0).sum())
        pos_weight = n_neg / max(n_pos, 1.0)
        print(f"train melanoma {int(n_pos)} / {len(train_df)}  pos_weight {pos_weight:.2f}")
        for seed in args.seeds:
            train_seed(seed, train_df, val_df, args, device, pos_weight)
    calibrate_and_save(args, device)


if __name__ == "__main__":
    main()
