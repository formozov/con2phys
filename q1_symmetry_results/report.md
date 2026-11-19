# Q1 paired-difference symmetry check

The saved full-precision rates in `q7_results/unit_features.csv` contain 1,449 neurons. All 54 reconstructed animal-area means match Q1's displayed values within 4.86e-07 Hz (the notebook displays six decimal places). This check uses those rates; it does not reload raw spikes.

The assumption concerns the distribution of animal-level paired differences under the null. Plots centered at the observed median diagnose shape, not whether the effect is zero. A nonzero observed mean alone is not evidence against symmetry.

## Descriptive shape diagnostics

| Contrast | Mean (Hz) | Median (Hz) | Sample skewness | Quartile skewness |
|---|---:|---:|---:|---:|
| Area 2 - Area 1 | -2.684 | -2.565 | -0.621 | +0.403 |
| Area 3 - Area 1 | -1.003 | -1.115 | -0.674 | +0.204 |
| Area 3 - Area 2 | 1.680 | 1.127 | +0.419 | +0.413 |

The two Area 1 contrasts have longer negative extremes, including mouse 14 (-10.398 Hz for Area 2 - Area 1; -10.214 Hz for Area 3 - Area 1). Area 3 - Area 2 has positive sample skewness. The sign of the quartile skewness differs from the third-moment skewness for the Area 1 contrasts, showing that tail behavior and central shape differ. Skewness near zero is necessary (when the third moment exists), but not sufficient, for symmetry. These are descriptive diagnostics, not formal symmetry p-values. With 18 animals, symmetry cannot be confirmed from these observations.

## Sensitivity to the significance-test choice

The bootstrap-t test uses 200,000 resamples (seed 42) of null-centered animal-level paired differences, recalculating the standard error in every resample. The same animal indices are used across contrasts. Two-sided p-values use (extreme + 1)/(B + 1). Holm correction is applied separately to the three sign-flip p-values and the three bootstrap-t p-values. Bootstrap-t is approximate; it does not make an exact sign-symmetry assumption and still needs independent representative animals and adequate sampling of the difference distribution.

| Contrast | Sign-flip p, Holm | Bootstrap-t p, Holm |
|---|---:|---:|
| Area 2 - Area 1 | 0.00394 | 0.00855 |
| Area 3 - Area 1 | 0.25964 | 0.25670 |
| Area 3 - Area 2 | 0.01402 | 0.02258 |

The significance decisions at adjusted p < 0.05 agree between the two procedures. This is a sensitivity check, not a rule to choose a test based on a preliminary symmetry test. The computed bootstrap-t p-values are a separate sensitivity analysis; Q1's stored outputs are unchanged.

![Paired differences and symmetry plots](paired_difference_symmetry.png)

## References

- Hesterberg (2015), *What Teachers Should Know About the Bootstrap*: https://doi.org/10.1080/00031305.2015.1089789

Reproduce: `python q1_symmetry.py`. Numerical diagnostics, raw paired differences, and animal-area means are saved alongside this report.
