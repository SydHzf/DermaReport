# Progress tracker

Last updated: 2026-11-15 (external set frozen as BCN20000)

| Day | Focus | Status |
|---|---|---|
| 1 | Repo, analysis plan, data tests, start ISIC val | in progress |
| 2 | Finish ISIC train/test + BCN subset + overlap | in progress |
| 3 | Preprocess + ABCD on expert masks | not started |
| 4–5 | U-Net | not started |
| 6–7 | ResNet ensemble, MC Dropout, temperature | not started |
| 8 | Bayesian Network | not started |
| 9 | Free energy \(F\) | not started |
| 10 | \(G(\pi)\) | not started |
| 11–12 | H1–H4 evaluation | not started |
| 13–14 | Gradio | not started |
| 15 | Report + defence | not started |

## Hypotheses

| ID | Claim | Evidence |
|---|---|---|
| H1 | Referring uncertain ISIC cases reduces missed melanomas | not yet tested |
| H2 | External site: more overconfidence, weaker uncertainty benefit | not yet tested |
| H3 | \(F\) rises on BCN vs ISIC and beats plain confidence for shift | not yet tested |
| H4 | At equal workload, \(G(\pi)\) misses fewer melanomas than confidence threshold | not yet tested |

## Blockers

- BCN: download collection 249 subset via `download_bcn20000()`; no expert masks (ABCD on U-Net masks at test time).
- GPU: Kaggle or Colab from Day 4. Not needed for data download.

## Do not tick a component unless it actually runs on real data.
