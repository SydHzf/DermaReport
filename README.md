# DermaReport

A research screening assistant for **dermoscopic** images: segment the lesion, measure ABCD-style features, form two opinions (ResNet18 ensemble and a Bayesian network), self-check with a free-energy-inspired score, and decide report / review / urgent referral under asymmetric costs.

**Research use only. Not a medical diagnosis.**

## 15-day status

See [docs/15_DAY_PLAN.md](docs/15_DAY_PLAN.md) and [docs/PROGRESS.md](docs/PROGRESS.md). Analysis settings are frozen in [docs/ANALYSIS_PLAN.md](docs/ANALYSIS_PLAN.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tests/test_data.py
```

Then follow [docs/DATA.md](docs/DATA.md). External test set is **BCN20000** (frozen). Do not upload those images.

## What “self-aware” means here

The system computes over its **own predictive distributions** (disagreement and surprise). It does not mean consciousness.

## Team

- Syed Huzaifa Ali — implementation owner for this 15-day run (probabilistic methods, experiments, and currently the full pipeline).
- Muhammad Shaheer Ahmad Chishty — may contribute via GitHub; methodology stays as in the proposal.
