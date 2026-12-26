# Rubric alignment for the DermaReport paper

The course rubric is out of 20 marks, in four criteria of 5. The paper can support the written criteria. It cannot by itself earn the oral, Turnitin, or code-originality marks.

## Criterion 1 — Report and proposal

The proposal is the source of the motivation, hypotheses, and intended scope. The paper follows that scope and then reports what was actually implemented.

The rubric also requires a Turnitin score under 15% and no AI content, with both reports from the library. This draft was produced with an AI assistant. It will not meet that rule until the authors rewrite it in their own words and run the required checks. The proposal already declared earlier AI assistance.

## Criterion 2 — Novelty, innovation, and real-world impact

The paper states the clinical problem: a melanoma score that cannot be checked, a confident miss, and a drop in performance at a new hospital.

The claimed novelty is limited and specific. ABCD measurements are a second probability, not only an explanation. The action uses an explicit cost for a missed melanoma. The external test was locked before BCN20000 was scored.

The real-world limit is also stated. The demo is a local research screen, not a medical device. Under the locked costs the system never writes a discharge report, so it is not yet a practical triage budget.

## Criterion 3 — Code originality

The paper does not claim that every line was written without assistance. The proposal declared that an AI assistant drafted a first version of the code. The implementation that the paper describes is the code in this repository: U-Net, five ResNet18 seeds, naive Bayes, free-energy-inspired score, cost rule, and Gradio demo.

Code originality is judged from the repository and the viva, not from the paper alone.

## Criterion 4 — MVP and research output

The MVP is the local Gradio demo described in Section IV-D. It shows the outline, the measurements, both opinions, the self-check, the action, and the research disclaimer. It is not hosted on Hugging Face Spaces, which the proposal had named.

The research output is this IEEE conference-format paper, compiled to five pages including references. The results are the locked H1–H4 tables, plus segmentation and ranking numbers measured from the saved masks and predictions.

## What the results actually show

| Hypothesis | Paper finding |
|---|---|
| H1 | Supported for the confidence rule on ISIC test: misses fall from 3.33 to 2.00 per 100 images at the 10% target. |
| H2 | Not supported as stated. ECE is lower on BCN20000 than on the ISIC test split. The confidence rule does miss more melanomas on BCN20000. |
| H3 | Not supported. Mean F does not rise, and F separates the two sites worse than chance. |
| H4 | The equal-workload comparison could not be run. At the locked costs the rule never reports, so it misses no melanoma and also never meets the 10–30% review targets. |

Negative results are reported as findings, which matches the proposal.
