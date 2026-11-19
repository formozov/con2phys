# Q6: directed functional connectivity across all animals

**Not enough diagnostically qualified, independent mice to establish the strongest directed connection.**

Descriptively, 3->1 has the highest mean among the three questionnaire options (0.01688; 16 mice). This includes diagnostic-warning fits and is not a validated directional inference.

## Fitted-score rankings (descriptive)

| Signals | Largest mean direction | Mean GC | Mice |
|---|---|---:|---:|
| LFP->LFP | 2->1 | 0.02362 | 16 |
| LFP->spikes | 1->3 | 0.00723 | 15 |
| spikes->LFP | 3->1 | 0.02562 | 15 |
| spikes->spikes | 1->2 | 0.00684 | 16 |

## Questionnaire LFP options

| Variant | Direction | Mean GC | Pointwise 95% mouse CI | Mice |
|---|---|---:|---|---:|
| all_fits_descriptive | 1->2 | 0.01601 | 0.01245 to 0.02057 | 16 |
| all_fits_descriptive | 3->2 | 0.01385 | 0.01110 to 0.01659 | 16 |
| all_fits_descriptive | 3->1 | 0.01688 | 0.01344 to 0.02099 | 16 |

## Model diagnostics

| Model | Status | Epochs / exclusion records |
|---|---|---:|
| LFP-LFP | diagnostic_warning | 1233 |
| LFP-LFP | ok | 63 |
| spike-LFP | diagnostic_warning | 1161 |
| spike-LFP | excluded | 2 |
| spike-LFP | ok | 4 |
| spike-spike | diagnostic_warning | 1152 |
| spike-spike | excluded | 2 |
| spike-spike | ok | 13 |

## Design and inference

Attempted 18 recordings. Sampling 500 Hz; 10-ms bins; 10 lags (100-ms maximum history); complete 60-s nonoverlapping epochs. max_epochs=None.

LFP channels are reduced by their exact median, then boxcar averaged within bins. Spikes are pooled within each area and counted in the same bins. All three areas enter each model. Mixed six-signal models condition on the other four signals. No zero-phase temporal filtering or automatic spike realignment is applied. Complete epochs use the entire recording; trailing incomplete epochs are discarded.

The original 10-ms/100-ms/60-s model is retained. GC is log(restricted/full residual variance), in natural-log units. The optimized single-target Wald calculation is algebraically equivalent to the original restricted regressions and statsmodels VAR F tests; independent tests check equality.

Qualified models require stability, ADF p<0.05 for every input, and residual-whiteness p>=0.05. A qualified mouse summary additionally requires at least 10 qualified epochs and 50% of all attempted epochs for that model. These thresholds precede ranking. A diagnostic pass does not prove model adequacy. Failure of these checks makes fitted-score rankings descriptive.

Each mouse contributes its median across retained epochs. Group means give mice equal weight. Pointwise 95% intervals use 10000 paired mouse resamples. Complete mice are paired across all directions in each family. Group p values are reported only for qualified summaries with at least 8 mice; exact two-sided sign flips assume independent mice and symmetric paired differences. Epochs are not biological replicates. Holm correction covers 3 contrasts among the questionnaire LFP options; exploratory all-six families have 15 contrasts per signal scope/cohort. These families are separate; there is no global correction across all exploratory analyses.

Epoch-level BH correction is applied once across all qualified, primary-cohort exported tests in the completed dataset run. Those tests ask whether individual predictive coefficients are zero; they are not the mouse-level tests of which direction is largest.

## Coverage and duplicates

LFP-only fits remain available when spike/LFP timing or metadata fails. The inherited whole-recording alignment check excludes spike and mixed models when any spike is outside [0, LFP_samples/fs); no offsets are invented. Bounds agreement alone cannot establish exact synchronization.

Primary LFP-dependent comparisons exclude every member of exact duplicated-LFP groups. A sensitivity keeps the lowest-ID representative. Spike-only models do not use LFP values and are not excluded merely because LFP files duplicate. Exact duplicate groups: [{'num_rec': 11, 'duplicate_group': '11,12'}, {'num_rec': 12, 'duplicate_group': '11,12'}].

Inspect recording_qc.csv, qc.csv, per_mouse.csv, direction_summary.csv and paired_comparisons.csv for actual cohorts, retained epoch fractions and missing estimates. Input SHA-256 hashes and source/version provenance are exported; completed per-mouse checkpoints can be resumed only with matching inputs, settings and source.

## Interpretation limits

Conditional Granger connectivity measures predictive directionality, not anatomical or intervention-based causation. Shared inputs, reference, signal mixing, behavior, unobserved areas and unequal recorded neuron counts can affect estimates. Boxcar averaging has limited anti-alias rejection. This is a time-domain model, not frequency-specific connectivity. Sparse spike counts are treated by a linear population model rather than a point-process model. Mouse bootstrap intervals do not propagate every source of within-mouse estimation uncertainty. The largest all-six direction may be absent from the questionnaire choices; both rankings are explicitly retained.

Sources: [statsmodels VAR Granger F test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_causality.html); [VAR residual-whiteness test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_whiteness.html).