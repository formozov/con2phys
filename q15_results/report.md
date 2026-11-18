# Q15: LFP complexity during [stim_start, trial_end)

**Area 1 has the highest mean full-interval MSE AUC.** It exceeds both alternatives in the corrected paired AUC contrasts.

This is a conditional temporal-diversity ranking, not proof of the richest neural computation.

| Area | Mean normalized AUC (nats) | Pointwise 95% mouse CI | Mice |
|---|---:|---|---:|
| 1 | 1.4484 | 1.3607 to 1.5182 | 16 |
| 2 | 1.2179 | 1.1424 to 1.2761 | 16 |
| 3 | 1.3302 | 1.2573 to 1.3853 | 16 |

Primary MSE Holm correction covers three contrasts at four scales plus AUC (15 tests).

| AUC contrast | Difference | Pointwise 95% CI | Holm p |
|---|---:|---|---:|
| 1 minus 2 | 0.2305 | 0.1875 to 0.2769 | 0.00045776 |
| 1 minus 3 | 0.1182 | 0.0577 to 0.1746 | 0.0074158 |
| 2 minus 3 | -0.1123 | -0.1628 to -0.0651 | 0.0048828 |

## Sensitivity: descriptive AUC leaders

| Cohort | Setting | Highest mean area | Mice |
|---|---|---:|---:|
| primary | fixed | 1 | 16 |
| primary | full | 1 | 16 |
| retain_duplicate_representative | fixed | 1 | 17 |
| retain_duplicate_representative | full | 1 | 17 |
| strict_artifact | fixed | 1 | 16 |
| strict_artifact | full | 1 | 16 |

Scale-specific descriptive leaders: 2 ms: area 1; 4 ms: area 1; 6 ms: area 1; 10 ms: area 1.

## Noise and spectral controls

Fixed-window comparisons use shared channels and trials for observed, phase-randomized, and time-shuffled curves. Inspect surrogate_controls.png and area_summary.csv. A high shuffled score demonstrates that random sequences can score highly. Signed observed-minus-phase differences are diagnostics of organization beyond this spectral reference; their magnitude is not a biological complexity scale.

## Sampling and coverage

Configured channels per area: 3; all eligible full trials, up to 64 shared control trials per mouse; 5 surrogates of each type. Controls are descriptive MC reference means, not surrogate significance tests.

Primary excludes every member of exact duplicated-LFP groups. Duplicate details: [{'mouse': 11, 'duplicate_group': '11,12'}, {'mouse': 12, 'duplicate_group': '11,12'}].

No independent acquisition-clock calibration is available; fs=500 Hz and zero origin follow the existing notebooks. Trials beyond measured LFP coverage are rejected, never reconstructed. Data/QC, selected channels, trial bounds, coarse-series match counts, surrogate variability, paired cohorts and input SHA-256 hashes are exported.

## Interpretation limits

MSE/LZ are affected by noise, spectrum, reference, finite length, electrode sampling and preprocessing. The selected channels are not an estimate of an entire anatomical area. Sparse match thresholds do not eliminate entropy-estimation bias. Full-trial and fixed-window cohorts can differ; inspect retained counts. Mouse-bootstrap intervals condition on sampled channels/trials and do not include all within-mouse uncertainty. Exploratory families have separate multiplicity correction.

## Sources

- [Costa et al., 2002: Multiscale entropy](https://physionet.org/files/mse/1.0/papers/prl-2002.pdf).
- [PhysioNet MSE implementation and conventions](https://www.physionet.org/files/mse/1.0/mse-1.htm).
- [Schartner et al., 2015: neural complexity and surrogate controls](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0133532).
- [Kosciessa et al., 2020: spectral and scale pitfalls of neural MSE](https://pmc.ncbi.nlm.nih.gov/articles/PMC7241858/).