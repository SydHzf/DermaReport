# DermaReport

DermaReport is a research screen for dermoscopic photographs. It outlines the lesion, measures ABCD-style features, forms two opinions of the same image, computes a self-check score, and chooses one of three actions: written report, clinician review, or urgent appointment.

**Research use only. This is not a medical diagnosis and must not be used to decide care.**

A low score is not an all-clear. The three actions are routing advice from the locked cost rule. They are not diagnoses.

## What the system does

One photograph goes through this path:

1. **Preprocess.** Shades of Gray colour normalisation, pad to a square, resize to 224×224.
2. **Outline.** A U-Net predicts the lesion mask.
3. **Measurements.** Asymmetry, border, colour count, and relative size are measured from the mask. Relative size is used in place of dermoscopic structure, because the photographs have no ruler and the code does not detect pigment networks or streaks.
4. **Opinion 1.** Five ResNet18 models, seeds 42–46, give a temperature-scaled melanoma probability. Each model keeps dropout on for 20 passes at score time.
5. **Opinion 2.** A naive Bayes model, fit only on ISIC 2017 training features from expert outlines, gives a second melanoma probability from the four measurements.
6. **Self-check.** The score \(F\) adds the disagreement of the two probabilities to the surprise of the measured pattern under the training distribution. This score is inspired by free energy. It is not a variational bound, and the system is not claimed to be self-aware in a psychological sense.
7. **Action.** A cost rule chooses report, review, or urgent. A missed melanoma is a melanoma whose action is report.

The local demo is a Gradio page. It shows the outline, the four measurements, both probabilities, the self-check, and the chosen action. It is not hosted as a public site, and BCN photographs are not shown in it.

## Repository layout

| Path | Contents |
|---|---|
| `dermareport/` | Package: data, models, measurements, decision rule, training, evaluation, and the demo |
| `tests/` | Checks that do not need the real photographs |
| `outputs/` | Predictions, feature tables, the Bayes model, and the hypothesis results |
| `README.md` | Setup, data, pipeline, demo, and saved results |

Run every command from the repository root.

These stay off GitHub:

- `datasets/` — ISIC 2017 and BCN20000 photographs
- `archives/` — local zip snapshots
- `paper/` — course paper and figures
- `docs/` — working notes
- `outputs/models/*.pt` — trained U-Net and ResNet weights
- `outputs/masks_unet/` — predicted lesion masks
- `outputs/predict_cache/` — inference cache
- `notebooks/` — scratch notebooks

Download the photographs with the commands below. Train the models, or place the saved weights in `outputs/models/`, before running the demo.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements-lock.txt` records the versions used for the saved run. Training and full scoring need a GPU. The demo can run on CPU from the saved weights.

Optional path overrides:

```bash
export DERMA_DATA=/path/to/datasets
export DERMA_OUT=/path/to/outputs
```

## Data

- **ISIC 2017** is the training and same-site test set: 2,000 train, 150 validation, 600 test images, with expert outlines. Direct zips: `https://isic-archive.s3.amazonaws.com/challenges/2017/`
- **BCN20000** is the frozen external set: ISIC Archive collection 249, subset of 2,000 images, seed 42, 1,000 melanoma and 1,000 non-melanoma. It has no expert outlines.
- **PH2** was the planned alternative and was not used. The registration form was unavailable before any external score was inspected.

```bash
python -c "from dermareport import data; data.download_isic2017(('val',))"
python -c "from dermareport import data; data.download_isic2017(('train','test'))"
python -c "from dermareport import data; data.download_bcn20000()"
python -c "from dermareport import data; data.check_no_overlap(data.load_isic2017('train'), data.load_bcn20000())"
```

Expected ISIC layout under `datasets/isic2017/`:

- `ISIC-2017_Training_Data/`, `..._Part1_GroundTruth/`, `..._Part3_GroundTruth.csv`
- same pattern for Validation and Test_v2

BCN download writes `datasets/bcn20000/metadata.csv`, `subset.csv`, and `images/*.jpg`. Do not commit or upload BCN20000 images. Do not change the external set after looking at BCN scores.

## Pipeline

Thresholds, temperature, the \(F\) reference, and \(\lambda\) are chosen on ISIC validation only. The ISIC test split and the BCN subset are scored once. Locked settings also live in `dermareport/config.py`.

```bash
python -m dermareport.extract_abcd
python -m dermareport.fit_bn
python -m dermareport.train_unet
python -m dermareport.train_resnet
python -m dermareport.predict_gpu
python -m dermareport.train_unet --predict-only
python -m dermareport.extract_unet_abcd
python -m dermareport.evaluate_hypotheses
```

What each step writes:

| Command | Main output |
|---|---|
| `extract_abcd` | `outputs/features_isic_expert.csv` from expert outlines |
| `fit_bn` | `outputs/bn_model.json`, fit on ISIC train only |
| `train_unet` | `outputs/models/unet_best.pt` |
| `train_resnet` | `outputs/models/resnet18_seed42.pt` … `seed46.pt`, and ISIC predictions |
| `predict_gpu` | ISIC and BCN scores from the saved weights. Does not train |
| `train_unet --predict-only` | `outputs/masks_unet/` |
| `extract_unet_abcd` | `outputs/features_unet.csv` and `outputs/bn_unet.csv` |
| `evaluate_hypotheses` | `outputs/validation_policy.json`, `outputs/h1_h4.csv`, `outputs/h3_shift.json` |

Useful checks and short runs:

```bash
python -m dermareport.data
python -m dermareport.train_unet --epochs 1 --limit 8 --no-masks
python -m dermareport.train_resnet --seeds 42
pytest tests
```

## Demo

The demo needs `outputs/models/unet_best.pt`, the five ResNet checkpoints, `outputs/bn_model.json`, and `outputs/validation_policy.json`. The weight files stay local.

```bash
python -m dermareport.app
```

The page is a laptop research screen. It draws the U-Net outline over the photo, then shows a three-page report: what to do (whether to contact a doctor, why, and the next steps), measurements (the four ABCD values against the training images), and details (both opinions, action costs, and the self-check). **Print or save as PDF** prints all three pages. The layout lives in `dermareport/ui.py`. The page states that the output is a research result, not a diagnosis.

With the locked costs and \(\lambda = 0\), the average melanoma score maps to bands of about below 1% report, 1–20% review, and 20% and up urgent. Nobody is discharged by a low score.

## Saved results

The locked tables are already in `outputs/`:

- `h1_h4.csv` — ranking, calibration, referral rules, and missed melanomas
- `validation_policy.json` — temperature, \(F\) reference, and the frozen \(\lambda\)
- `h3_shift.json` — whether \(F\) separates BCN images from ISIC test images

Do not retune costs, thresholds, or \(\lambda\) after reading the test or BCN rows.

## Team

- Muhammad Shaheer Ahmad Chishty
- Syed Huzaifa Ali

Department of Artificial Intelligence, FAST-NUCES, Karachi.
