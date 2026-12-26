"""Loading the three datasets into one common table.

Every loader returns a pandas DataFrame with the same columns:
    image_id   text id (no extension)
    path       full path to the photo
    mask_path  path to the expert outline, or None if the dataset has none
    label      1 = melanoma, 0 = not melanoma
    source     "isic2017" | "bcn20000" | "ph2"
    split      "train" | "val" | "test" | "external"
    (PH2 also has `subtype`: common nevus / atypical nevus / melanoma)

Nothing here needs PyTorch, so Person 2 can use it on a laptop.
"""
from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config

COLUMNS = ["image_id", "path", "mask_path", "label", "source", "split"]

_OPENER = urllib.request.build_opener()
_OPENER.addheaders = [("User-Agent", "DermaReport/1.0 (student research; FAST-NUCES)")]
urllib.request.install_opener(_OPENER)


# ------------------------------------------------------------------ helpers
def _index_folder(folder: Path, exts=config.IMG_EXTS, skip=("superpixels",)) -> dict:
    """{file stem: path} for every image file under `folder` (recursive)."""
    out = {}
    if not folder.exists():
        return out
    for p in folder.rglob("*"):
        if p.suffix.lower() in exts and not any(s in p.stem for s in skip):
            out[p.stem] = p
    return out


def summarize(df: pd.DataFrame, name: str = "") -> None:
    n = len(df)
    mel = int((df["label"] == config.MELANOMA).sum())
    masks = int(df["mask_path"].notna().sum())
    print(f"[{name or df['source'].iloc[0]}] {n} images | melanoma {mel} "
          f"({100 * mel / max(n, 1):.1f}%) | with masks {masks}")


# ------------------------------------------------------------------ ISIC 2017
def _progress(block_n: int, block_size: int, total: int) -> None:
    got = block_n * block_size
    if total <= 0:
        print(f"\r  {got / 1e6:.1f} MB", end="", flush=True)
        return
    pct = min(100.0, 100.0 * got / total)
    print(f"\r  {pct:5.1f}%  {got / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)


def _looks_like_html(path: Path) -> bool:
    with path.open("rb") as f:
        head = f.read(32).lstrip().lower()
    return head.startswith(b"<!doctype") or head.startswith(b"<html")


def _download_file(url: str, target: Path) -> None:
    """Write to a .part file so a crashed download is never treated as complete."""
    tmp = target.with_suffix(target.suffix + ".part")
    print("downloading", url)
    urllib.request.urlretrieve(url, tmp, reporthook=_progress)
    print()
    if tmp.stat().st_size < 1000 or _looks_like_html(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download is not a real file (HTML redirect or empty): {url}\n"
            "Check the URL in config.ISIC2017_URLS."
        )
    tmp.replace(target)


def download_isic2017(splits=("val",), data_dir: Path = config.ISIC_DIR) -> None:
    """Download + unzip ISIC 2017. Start with ("val",) (about 0.9 GB) to test."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for url in config.ISIC2017_URLS[split]:
            target = data_dir / url.split("/")[-1]
            if target.suffix == ".zip" and (data_dir / target.stem).exists():
                print("already extracted:", target.stem)
                continue
            if target.exists() and (
                target.stat().st_size < 1000
                or _looks_like_html(target)
                or (target.suffix == ".zip" and not zipfile.is_zipfile(target))
            ):
                print("removing broken file", target)
                target.unlink()
            if not target.exists():
                _download_file(url, target)
            if target.suffix == ".zip":
                print("extracting", target.name)
                with zipfile.ZipFile(target) as z:
                    z.extractall(data_dir)
                target.unlink()  # free disk space (Kaggle has ~20 GB)
                print("done", target.stem)
            else:
                print("saved", target.name)


def load_isic2017(split: str = "train", data_dir: Path = config.ISIC_DIR) -> pd.DataFrame:
    spec = config.ISIC2017[split]
    labels = pd.read_csv(data_dir / spec["labels"])
    # Official columns: image_id, melanoma (0.0/1.0), seborrheic_keratosis (0.0/1.0)
    imgs = _index_folder(data_dir / spec["images"])
    masks = _index_folder(data_dir / spec["masks"])

    rows, missing = [], 0
    for _, r in labels.iterrows():
        iid = str(r["image_id"])
        if iid not in imgs:
            missing += 1
            continue
        rows.append(dict(
            image_id=iid,
            path=str(imgs[iid]),
            mask_path=str(masks[iid + "_segmentation"]) if iid + "_segmentation" in masks else None,
            label=int(float(r["melanoma"]) >= 0.5),
            source="isic2017",
            split=split,
        ))
    if not rows:
        raise FileNotFoundError(f"No ISIC {split} images found under {data_dir}. "
                                f"Expected folder {spec['images']}/")
    if missing:
        print(f"WARNING: {missing} labelled images not found on disk (ISIC {split})")
    return pd.DataFrame(rows, columns=COLUMNS)


# ------------------------------------------------------------------ BCN20000
_BCN_DIAG_COLS = ("diagnosis", "diagnosis_1", "diagnosis_2", "diagnosis_3", "dx")
_BCN_ID_COLS = ("isic_id", "image_id", "image_name", "lesion_id")


def _bcn_label_frame(meta: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    id_col = next((c for c in _BCN_ID_COLS if c in meta.columns), None)
    diag_cols = [c for c in _BCN_DIAG_COLS if c in meta.columns]
    if id_col is None or not diag_cols:
        raise ValueError(f"Cannot find id/diagnosis columns. Columns are: {list(meta.columns)}")
    diag = meta[diag_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    labeled = meta.assign(_diag=diag, _label=diag.str.contains("melanoma").astype(int))
    labeled = labeled[labeled["_diag"].str.strip() != ""].copy()
    labeled[id_col] = labeled[id_col].astype(str)
    return labeled, id_col


def _stratify_bcn(meta: pd.DataFrame, max_images: int | None, seed: int) -> pd.DataFrame:
    """All melanomas that fit, then fill with non-melanoma. Frozen seed.

    If there are more melanomas than `max_images`, keep half the budget for
    non-melanoma so H2/H4 still have both classes (proposal target ~2000).
    """
    labeled, id_col = _bcn_label_frame(meta)
    if max_images is None or len(labeled) <= max_images:
        return labeled
    rng = np.random.RandomState(seed)
    mel = labeled[labeled["_label"] == 1]
    ben = labeled[labeled["_label"] == 0]
    if len(mel) <= max_images:
        n_mel = len(mel)
        n_ben = min(len(ben), max_images - n_mel)
    else:
        n_ben = min(len(ben), max_images // 2)
        n_mel = min(len(mel), max_images - n_ben)
    take_mel = rng.choice(mel[id_col].values, size=n_mel, replace=False)
    take_ben = rng.choice(ben[id_col].values, size=n_ben, replace=False) if n_ben else []
    keep = set(take_mel) | set(take_ben)
    return labeled[labeled[id_col].isin(keep)]


def download_bcn20000(data_dir: Path = config.BCN_DIR, max_images: int = config.BCN_MAX_IMAGES,
                      seed: int = config.SEED, workers: int = 8) -> pd.DataFrame:
    """Download official BCN20000 metadata, freeze a 2000-image subset, fetch JPEGs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = data_dir / "images"
    img_dir.mkdir(exist_ok=True)
    meta_path = data_dir / "metadata.csv"
    subset_path = data_dir / "subset.csv"

    if not meta_path.exists() or meta_path.stat().st_size < 1000:
        print("downloading BCN20000 metadata (collection", config.BCN_COLLECTION_ID, ")")
        urllib.request.urlretrieve(config.BCN_METADATA_URL, meta_path)
        if _looks_like_html(meta_path):
            meta_path.unlink()
            raise RuntimeError("BCN metadata URL returned HTML, not CSV.")
    meta = pd.read_csv(meta_path)
    print(f"BCN metadata rows: {len(meta)}")

    if subset_path.exists():
        subset = pd.read_csv(subset_path)
        print("using frozen subset.csv (", len(subset), "rows )")
    else:
        subset = _stratify_bcn(meta, max_images, seed)
        subset.to_csv(subset_path, index=False)
        n_mel = int(subset["_label"].sum()) if "_label" in subset.columns else -1
        print(f"froze subset: {len(subset)} images | melanoma {n_mel}")

    labeled, id_col = _bcn_label_frame(subset if "_label" in subset.columns else meta)
    if "_label" not in subset.columns:
        labeled = labeled[labeled[id_col].isin(subset[id_col].astype(str))]
    else:
        labeled = subset
        labeled[id_col] = labeled[id_col].astype(str)

    def _one(iid: str) -> str:
        dest = img_dir / f"{iid}.jpg"
        if dest.exists() and dest.stat().st_size > 1000 and not _looks_like_html(dest):
            return "skip"
        url = config.BCN_IMAGE_URL.format(isic_id=iid)
        tmp = dest.with_suffix(".jpg.part")
        urllib.request.urlretrieve(url, tmp)
        if tmp.stat().st_size < 1000 or _looks_like_html(tmp):
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"bad image download for {iid}")
        tmp.replace(dest)
        return "ok"

    ids = labeled[id_col].astype(str).tolist()
    done = err = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_one, iid): iid for iid in ids}
        for i, fut in enumerate(as_completed(futs), 1):
            iid = futs[fut]
            try:
                fut.result()
                done += 1
            except Exception as e:
                err += 1
                print(f"\nFAIL {iid}: {e}")
            if i % 25 == 0 or i == len(ids):
                print(f"\r  images {i}/{len(ids)}  ok={done} fail={err}", end="", flush=True)
    print()
    if err:
        print(f"WARNING: {err} BCN images failed; re-run download_bcn20000 to retry")
    return load_bcn20000(data_dir, max_images=None, seed=seed)


def load_bcn20000(data_dir: Path = config.BCN_DIR, max_images: int | None = config.BCN_MAX_IMAGES,
                  seed: int = config.SEED) -> pd.DataFrame:
    """Images + metadata from the ISIC BCN20000 collection. No expert outlines.

    If `subset.csv` exists (written by download_bcn20000), that frozen list is used.
    """
    csvs = sorted(p for p in data_dir.rglob("*.csv") if p.name != "subset.csv")
    subset_path = data_dir / "subset.csv"
    if not csvs and not subset_path.exists():
        raise FileNotFoundError(f"No metadata CSV found under {data_dir}")
    meta = pd.read_csv(subset_path if subset_path.exists() else csvs[0])
    labeled, id_col = _bcn_label_frame(meta)
    imgs = _index_folder(data_dir)
    labeled = labeled[labeled[id_col].isin(imgs)]
    if labeled.empty:
        raise FileNotFoundError("Metadata ids do not match any image file names.")
    if not subset_path.exists() and max_images and len(labeled) > max_images:
        labeled = _stratify_bcn(labeled, max_images, seed)

    return pd.DataFrame(dict(
        image_id=labeled[id_col].astype(str).values,
        path=[str(imgs[i]) for i in labeled[id_col].astype(str)],
        mask_path=None,
        label=labeled["_label"].values,
        source="bcn20000",
        split="external",
    ), columns=COLUMNS)


# ------------------------------------------------------------------ PH2
PH2_EXPECTED = {"common nevus": 80, "atypical nevus": 80, "melanoma": 40}
_PH2_CODE = {0: "common nevus", 1: "atypical nevus", 2: "melanoma"}


def _read_ph2_labels(root: Path) -> dict:
    """{image id: subtype}. Tries a labels.csv you made, then the official spreadsheet."""
    csv = next(iter(root.rglob("labels.csv")), None)
    if csv is not None:                                  # columns: image_id, diagnosis
        t = pd.read_csv(csv)
        return {str(a): str(b).strip().lower() for a, b in zip(t["image_id"], t["diagnosis"])}

    xlsx = next(iter(list(root.rglob("*.xlsx")) + list(root.rglob("*.xls"))), None)
    if xlsx is None:
        raise FileNotFoundError("No PH2 labels found. Put the official PH2_dataset.xlsx under "
                                f"{root}, or create labels.csv with columns image_id,diagnosis.")
    raw = pd.read_excel(xlsx, header=None)
    hdr = next(i for i in range(len(raw)) if "Image Name" in raw.iloc[i].astype(str).tolist())
    table = raw.iloc[hdr + 1:].copy()
    table.columns = raw.iloc[hdr].astype(str).str.strip()
    table = table[table["Image Name"].astype(str).str.startswith("IMD")]
    # "Clinical Diagnosis" is coded 0/1/2 in the official sheet - CHECK against your copy.
    return {str(a): _PH2_CODE[int(b)] for a, b in zip(table["Image Name"], table["Clinical Diagnosis"])}


def load_ph2(root: Path = config.PH2_DIR) -> pd.DataFrame:
    """Official layout: IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp and IMDxxx_lesion/IMDxxx_lesion.bmp."""
    labels = _read_ph2_labels(root)
    imgs = _index_folder(root)
    rows = []
    for iid, subtype in labels.items():
        path = imgs.get(iid)
        if path is None:
            continue
        rows.append(dict(image_id=iid, path=str(path),
                         mask_path=str(imgs[iid + "_lesion"]) if iid + "_lesion" in imgs else None,
                         label=int(subtype == "melanoma"), source="ph2", split="external",
                         subtype=subtype))
    if not rows:
        raise FileNotFoundError(f"No PH2 images matched the labels under {root}")
    df = pd.DataFrame(rows)
    counts = df["subtype"].value_counts().to_dict()
    print("PH2 class counts:", counts, "| expected:", PH2_EXPECTED)
    if counts != PH2_EXPECTED:
        print("WARNING: your PH2 copy is not the full 200 images (80/80/40). Check the download.")
    return df


def load_external(which: str = config.EXTERNAL) -> pd.DataFrame:
    return load_ph2() if which == "ph2" else load_bcn20000()


# ------------------------------------------------------------------ safety checks
def file_hash(path: str) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def check_no_overlap(a: pd.DataFrame, b: pd.DataFrame, by_hash: bool = True) -> int:
    """Stop if any image appears in both tables (by id, and by file content).

    Report the number in your write-up, even if it is 0."""
    shared_ids = set(a["image_id"]) & set(b["image_id"])
    shared = len(shared_ids)
    if by_hash:
        ha = {file_hash(p) for p in a["path"]}
        hb = {file_hash(p) for p in b["path"]}
        shared = max(shared, len(ha & hb))
    print(f"Overlap {a['source'].iloc[0]} vs {b['source'].iloc[0]}: {shared} images")
    if shared:
        raise ValueError(f"{shared} images appear in both sets - remove them before testing.")
    return shared


# ------------------------------------------------------------------ dataset object
def read_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_mask(path: str) -> np.ndarray:
    """Binary mask (0/1) from a grey-scale outline image."""
    return (np.asarray(Image.open(path).convert("L")) > 127).astype(np.uint8)


class DermDataset:
    """Works as a PyTorch Dataset (has __len__ and __getitem__) without importing torch.

    `transform(image, mask)` is where preprocessing / augmentation plugs in later.
    """
    def __init__(self, df: pd.DataFrame, transform=None, load_mask: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.load_mask = load_mask

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = read_rgb(r["path"])
        mask = read_mask(r["mask_path"]) if self.load_mask and r["mask_path"] else None
        if self.transform:
            img, mask = self.transform(img, mask)
        return img, mask, int(r["label"])


if __name__ == "__main__":
    # Quick check on your real data:  python -m dermareport.data
    for s in ("train", "val", "test"):
        try:
            summarize(load_isic2017(s), f"ISIC {s}")
        except FileNotFoundError as e:
            print(f"ISIC {s}: not downloaded yet ({e})")
    try:
        summarize(load_external(), f"external ({config.EXTERNAL})")
    except FileNotFoundError as e:
        print(f"external ({config.EXTERNAL}): not downloaded yet ({e})")
