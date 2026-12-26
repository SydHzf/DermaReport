# DermaReport — 15-day execution plan

**Owner:** Huzaifa (full pipeline). Shaheer may join later; merge via GitHub, do not fork the methodology.

**Rule:** ship a working end-to-end research pipeline before optional polish. GPU training (Days 4–7) happens on Kaggle or Colab; laptop work is data, features, BN, maths, evaluation, Gradio.

**Defensible approximations (stated in the report, not hidden):**

1. **Self-assessment score** \(F = D_{\mathrm{KL}}(p_{\mathrm{img}} \Vert p_{\mathrm{feat}}) + S(x)\), where \(S(x)\) is a training-referenced surprise / OOD score. This is *inspired by* variational free energy (disagreement + surprise), not a complete VFE bound.
2. **Decision layer** \(G(\pi) = \mathbb{E}[\mathrm{cost}(\pi, y)] + \lambda \cdot \mathrm{ambiguity}\). This is cost-sensitive selective prediction with an ambiguity term, not full active-inference EFE.

## Minimum viable research system (must exist by Day 13)

U-Net + ABCD + 5× ResNet18 + MC Dropout + temperature scaling + Bayesian Network + \(F\) + \(G(\pi)\) + ISIC + BCN20000 evaluation for H1–H4 + Gradio demo with research disclaimer.

---

### Days 1–2 — Data protocol (no GPU)

**Learn:** train / val / test vs external site; leakage; class imbalance; BCN CC-BY-NC licence.

**Do:** ISIC download (val first, then train+test); BCN collection 249 subset; run loaders; overlap check; freeze analysis plan.

**Done when:** `python -m dermareport.data` prints ISIC counts; BCN subset ~2000 with both classes; overlap with ISIC is 0; `tests/test_data.py` passes.

**Blocker:** ISIC/BCN download size and network. PH2 is dropped for this run.

### Day 3 — Preprocess + ABCD on expert masks

**Learn:** Shades of Gray; why we pad not stretch; ABCD definitions.

**Do:** square pad, colour constancy, ABCD on ISIC **expert** masks (not U-Net yet). Save `outputs/features_isic_expert.csv`.

**Done when:** four features exist for train/val/test; sanity plots (melanoma vs nevus for colour count / irregularity).

### Days 4–5 — U-Net (Kaggle/Colab)

**Learn:** encoder–decoder, skip connections, Dice vs BCE.

**Do:** train U-Net on ISIC train, pick checkpoint on val Dice. Save weights to `outputs/models/`.

**Done when:** val Dice reported; predicted masks saved for later ABCD comparison.

**Blocker:** GPU quota. Fallback: smaller U-Net, 128px, fewer epochs; still must beat a trivial “threshold the image” baseline.

### Days 6–7 — ResNet18 ensemble + MC Dropout + calibration

**Learn:** residual learning; ensemble epistemic uncertainty; MC Dropout as approximate Bayesian NN; temperature scaling.

**Do:** five seeds; MC Dropout at test time; fit temperature on **val only**. Save `outputs/predictions_isic.npz`.

**Done when:** melanoma AUC + ECE before/after temperature on ISIC val (not PH2).

### Day 8 — Bayesian Network (Opinion 2)

**Learn:** prior, likelihood, evidence, posterior; naive Bayes as a BN; discretising ABCD.

**Do:** CPDs from train expert features; \(p_{\mathrm{feat}}(y \mid a,b,c,d)\). Compare with \(p_{\mathrm{img}}\).

**Done when:** BN probabilities on ISIC val; disagreement examples inspected by eye.

### Day 9 — Free energy self-check

**Learn:** KL on Bernoulli opinions; surprise vs entropy; OOD vs disagreement.

**Do:** implement \(F\); set 90th percentile reference on val; histogram ISIC val vs (later) PH2.

**Done when:** \(F\) is a documented formula with units, not a pile of ad-hoc scores.

### Day 10 — \(G(\pi)\) decisions

**Learn:** cost-sensitive classification; selective prediction; risk–coverage.

**Do:** actions `{report, review, urgent}`; asymmetric costs; calibrate clinician-time on ISIC val to hit 10/20/30% referral.

**Done when:** policy is a function of \(p_{\mathrm{img}}, p_{\mathrm{feat}}, F\) with costs written down.

### Days 11–12 — Evaluation H1–H4 (BCN once)

**Learn:** AUROC of uncertainty for error; ECE; Brier; bootstrap CIs.

**Do:** lock code; run ISIC test; run BCN subset once; tables for H1–H4. Negative results stay negative.

**Done when:** results tables exist with 95% CIs and honest wording.

### Days 13–14 — Gradio app + report text

**Do:** upload → mask overlay, ABCD, both probabilities, badge, action, “How was this decided?”. No BCN images in the Space (CC-BY-NC).

**Done when:** local Gradio demo runs on an ISIC val image.

### Day 15 — Write-up, slides, defence rehearsal

**Do:** final report, limitations, oral answers to the defence list in `docs/PROGRESS.md`.

---

## Highest-risk tasks

1. GPU time for 5 ResNets + U-Net.
2. Theoretically sloppy \(F\) / \(G(\pi)\).
3. Bad U-Net masks poisoning ABCD and the BN.
4. Accidentally tuning on BCN.
5. Scope creep (full 19k BCN, phone photos, extra diseases, LLM report prose).

## What Huzaifa must be able to explain

Bayes in the BN; epistemic vs aleatoric; why 78% is not a frequency without calibration; what \(F\) is and is not; what \(G(\pi)\) is and is not; why the external test is frozen; operational self-assessment ≠ consciousness.
