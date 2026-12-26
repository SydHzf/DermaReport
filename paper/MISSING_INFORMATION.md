# Missing information and evidence

The paper uses only numbers that are in the saved outputs or that were measured from those outputs for this draft. The following items are still open.

## Needed from the authors before submission

- Author order is Muhammad Shaheer Ahmad Chishty, then Syed Huzaifa Ali. Emails are on the paper. No supervisor or course title was requested.
- Rewrite the paper in your own words if the course rule against AI-written text applies. Then obtain the Turnitin and AI reports required by the rubric.

## Measured for the paper, but not previously written into the frozen result files

These were computed from saved predictions, `outputs/bn_unet.csv`, and the saved U-Net masks. They were not used to change any locked threshold.

- Test Dice 0.821 and IoU 0.728 on 600 ISIC test masks versus expert outlines.
- Validation Dice 0.836 and IoU 0.748 on the saved original-resolution validation masks. The training log records checkpoint Dice 0.837.
- Feature-opinion AUC: validation 0.690, test 0.615, BCN20000 0.628.
- No-referral miss rate at threshold 0.5: 3.33 per 100 ISIC test images, and 14.10 per 100 BCN images.
- Error-detection AUC of F versus entropy.

If you want these in the repository tables as well, they should be written by a script and checked, not copied from the paper by hand.

## Not measured, and not claimed

- Risk–coverage curves.
- A clinician timing or agreement study.
- Fairness by skin tone.
- BCN20000 Dice, because that set has no expert outlines.
- A natural-prevalence BCN test. The frozen subset is 1,000 melanoma and 1,000 non-melanoma.
- Public hosting of the demo.
- The proposal augmentations beyond horizontal and vertical flips.

## Protocol facts the paper already states

- PH2 was replaced by BCN20000 on 15 November 2026, before external scores were inspected.
- Lambda stayed 0 because the locked costs already produced a 38% validation review rate.
- The cost table was not changed after the test or BCN results were seen.
