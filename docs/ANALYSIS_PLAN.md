# Analysis plan (locked before external testing)

This document freezes the experimental protocol. **Do not change these settings after looking at BCN20000 results.** If a change is scientifically necessary, record the date, the reason, and whether it happened before or after any BCN evaluation.

**Change log**

- 2026-11-15: External set switched from PH2 to **BCN20000** because the PH2 registration form was unavailable. The proposal allows either dataset. No BCN labels or model scores had been inspected.

## Question

Binary melanoma screening: `1 = melanoma`, `0 = not melanoma` (nevus, seborrheic keratosis, BCC, SCC, unknown dropped from the subset, etc.).

## Data

| Role | Dataset | Use |
|---|---|---|
| Train | ISIC 2017 train (2000) | Fit U-Net, 5× ResNet18, Bayesian Network CPDs, OOD reference |
| Validation | ISIC 2017 val (150) | Early stopping, temperature, costs, referral thresholds, F reference |
| Same-site test | ISIC 2017 test (600) | H1, calibration, segmentation, G(π) vs confidence baseline |
| External test | BCN20000 subset (~2000) | H2, H3, H4. **One look after freeze.** |

BCN subset rule (seed 42): drop rows with empty diagnosis; melanoma = any diagnosis field containing “melanoma”; take **all melanomas that fit in 2000**, otherwise cap melanoma at half the budget so both classes remain; fill the rest with non-melanoma. IDs are written to `datasets/bcn20000/subset.csv` and never redrawn.

BCN has **no expert lesion masks**. Dice/IoU is reported on ISIC only. ABCD on BCN uses **U-Net predicted masks**.

Licence: BCN images are typically **CC-BY-NC** (Hospital Clínic de Barcelona). Do not upload them to GitHub or Hugging Face. Cite Combalia et al. (arXiv:1908.02288) and Hernández-Pérez et al., Sci Data 2024.

Overlap: reject any image that matches ISIC 2017 by `image_id` or MD5 file hash.

## Locked hyperparameters (also in `config.py`)

- Image size: 224
- Ensemble: 5 ResNet18, seeds `[42, 43, 44, 45, 46]`
- MC Dropout passes: 20
- Referral rates for equal-workload comparison: 10%, 20%, 30%
- Free-energy “normal” reference: 90th percentile on ISIC **validation**
- Bootstrap resamples for 95% intervals: 1000
- External set: `bcn` (ISIC collection 249)

## Primary outcome

Missed melanomas per 100 images at additional referral rates 10 / 20 / 30%.

## What we will **not** claim without evidence

- That \(F\) is full Friston variational free energy.
- That \(G(\pi)\) is full active-inference Expected Free Energy over a generative model of observations.
- That the system is self-aware in a psychological sense.
- That a hypothesis is supported before the corresponding table exists.
