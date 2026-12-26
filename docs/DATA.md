# Datasets

## ISIC 2017 (training and same-site test)

Free (CC-0). Direct zips (current host):

`https://isic-archive.s3.amazonaws.com/challenges/2017/`

The older `isic-challenge-data.s3.amazonaws.com` host now returns an HTML redirect page. If you ever see `BadZipFile`, delete the tiny `.zip` and download again.

| Split | Images | Typical download |
|---|---|---|
| val | 150 | ~0.9 GB — start here |
| train | 2000 | large |
| test | 600 | large |

```bash
python -c "from dermareport import data; data.download_isic2017(('val',))"
python -m dermareport.data
python -c "from dermareport import data; data.download_isic2017(('train','test'))"
```

Expected layout under `datasets/isic2017/`:

- `ISIC-2017_Training_Data/`, `..._Part1_GroundTruth/`, `..._Part3_GroundTruth.csv`
- same pattern for Validation and Test_v2

## BCN20000 (external hospital) — frozen choice

Source: Hospital Clínic, Barcelona. ISIC Archive **collection 249** (~18,946 images). No expert outlines in this collection.

We do **not** download all 19k images and we do **not** use the mixed ISIC 2019 train zip (that also contains HAM10000).

```bash
python -c "from dermareport import data; data.download_bcn20000(); data.summarize(data.load_bcn20000(), 'BCN subset')"
```

Writes:

- `datasets/bcn20000/metadata.csv` — full collection metadata
- `datasets/bcn20000/subset.csv` — frozen ~2000 IDs (seed 42)
- `datasets/bcn20000/images/*.jpg`

Re-running the command skips files already on disk. Do not commit or upload these files (CC-BY-NC).

After ISIC is also present:

```bash
python -c "from dermareport import data; data.check_no_overlap(data.load_isic2017('train'), data.load_bcn20000())"
```

## PH2 (not used this run)

The PH2 form was unavailable. Kept in `data.py` only if we obtain it later; it is **not** the external test for H2–H4.
