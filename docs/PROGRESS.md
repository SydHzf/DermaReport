# Progress

The pipeline in this repository has been run on the locked protocol.

| Stage | Status |
|---|---|
| ISIC 2017 download and BCN20000 subset | done |
| Overlap check | done |
| ABCD on expert ISIC outlines | done |
| U-Net training | done |
| Five ResNet18 seeds, Monte Carlo dropout, temperature | done |
| Naive Bayes opinion | done |
| Free-energy-inspired score and cost rule | done |
| H1–H4 tables | done |
| Local Gradio demo | done |
| IEEE paper | done |

## Hypotheses

| ID | Claim | Result in `outputs/h1_h4.csv` and `outputs/h3_shift.json` |
|---|---|---|
| H1 | Referring uncertain ISIC cases reduces missed melanomas | Supported for the confidence rule |
| H2 | External site shows more overconfidence and a weaker uncertainty benefit | Not supported on ECE. The confidence rule does miss more melanomas on BCN20000 |
| H3 | \(F\) rises on BCN and detects the site shift better than entropy | Not supported |
| H4 | At equal workload, the cost rule misses fewer melanomas than the confidence rule | Could not be run. At the locked costs the rule never issues a written report |

The external set is BCN20000. PH2 was not used.
