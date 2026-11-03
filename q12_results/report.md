# Q12: During which trial segment is variable C best decoded?

**The highest average decoding is during stimulus to outcome, but a unique best segment is not established**: 74.8% balanced accuracy (mouse-bootstrap 95% CI 71.3% to 78.4%).

**The answer depends on the time window:** when comparing only the first 50 ms of each phase, outcome to trial end has the highest mean (65.6%). The full-phase ranking is not a window-independent result.

This answer concerns **C=0 versus C=2 on standard-duration, valid trials**, using spikes from all three recorded areas within each mouse. It does not establish decoding of the rare C=1 condition.

## Primary results

| Segment | Balanced accuracy | 95% CI |
|---|---:|---:|
| Trial start to stimulus | 50.8% | 49.4% to 52.3% |
| Stimulus to outcome | 74.8% | 71.3% to 78.4% |
| Outcome to trial end | 72.3% | 69.0% to 75.6% |
| Training-selected segment | 74.8% | 71.0% to 78.6% |

Chance balanced accuracy is 50%. Mice have equal weight; trial counts, folds and neurons are not independent biological replicates.

The three fixed-segment estimates support the segment comparison. The largest observed mean is a descriptive maximum and can be optimistic. The training-selected score independently evaluates the procedure that selects a segment using only inner training-validation data.

| Paired contrast | Difference (percentage points) | 95% CI | Holm-adjusted p |
|---|---:|---:|---:|
| Trial start to stimulus minus Stimulus to outcome | -23.91 | -28.04 to -20.08 | 2.28882e-05 |
| Trial start to stimulus minus Outcome to trial end | -21.43 | -24.90 to -17.88 | 2.28882e-05 |
| Stimulus to outcome minus Outcome to trial end | 2.48 | -0.55 to 5.47 | 0.133011 |

Paired exact two-sided sign-flip tests use mouse-level differences, with Holm correction across the three primary segment comparisons. These tests assume independent mice and sign exchangeability under the null; bootstrap intervals are unadjusted percentile intervals from 10,000 paired mouse resamples. Intervals condition on the fitted decoding procedure.

![Segment decoding](segment_decoding.png)

## Data and exclusions

Analyzed 18 numeric recording folders (treated as mice, as in earlier questions): 10,269 retained trials of 10,373 source rows, with 4,997 C=0 and 5,272 C=2 trials. Mouse identities beyond these folder identifiers are not supplied.

Timing QC excludes nonfinite or non-increasing events, duplicate starts/stimuli, intervals outside the observed spike span, overlaps with the next trial, and any phase longer than 30 s. Labels outside {0,1,2} are invalid; the specified binary analysis further requires C in {0,2}. A and B are not used to retain or reject trials.

Trial QC counts (first applicable status):

- ok: 10,269
- phase_longer_than_cap: 92
- invalid_event_order: 6
- nonfinite_event: 6

All 29 source C=1 trials fail the 30-s phase cap; these have approximately 60-s stimulus-to-outcome intervals. They are reported in `rare_C1_trials.csv`, not recoded into either binary class. Their scarcity and occurrence in only 5 recordings prevent a comparable three-category analysis across all mice. The cap follows Q11's existing QC and was not selected by decoding scores.

## Features and evaluation

The three segments are [trial_start, stim_start), [stim_start, outcome), and [outcome, trial_end). Each is divided into four equal relative-time bins. Features are square-root firing rates (spike count divided by exact bin duration), flattened across bins and all available neurons. The same trials, neurons, feature dimension and outer folds are used across the three segments within a mouse. No ITI spikes, padding, smoothing or outside-trial baseline enter the features.

The primary decoder is logistic regression with fixed C=0.1, balanced class weights, and training-only standardization. Five contiguous chronological blocks form the outer held-out folds, with one adjacent retained trial purged from training on each side. Three inner blocked folds select the segment by balanced accuracy; ties use the displayed segment order. Variable C is encoded as 0 -> 0, 2 -> 1. Thresholds are fixed at decision margin zero. Pool out-of-fold predictions within each mouse before computing balanced accuracy and ROC AUC; then average mice. This assesses within-recording held-out-block generalization, not forecasting or transfer to unseen mice.

## Controls and sensitivity analyses

| Variant | Start to stimulus | Stimulus to outcome | Outcome to end |
|---|---:|---:|---:|
| full_phase / LDA | 51.6% | 76.1% | 72.0% |
| phase_mean / logistic | 52.4% | 73.0% | 67.1% |
| fixed_50ms / logistic | 50.8% | 50.4% | 65.6% |
| timing_only / logistic | 51.6% | 58.9% | 53.0% |
| shuffled_labels / logistic | 50.2% | 49.5% | 48.7% |

Inner validation selected stimulus to outcome in 54 of 90 primary outer folds, outcome to end in 36, and the foreperiod in 0. Shrinkage LDA also favors the full stimulus-to-outcome phase over outcome-to-end (4.08 percentage points; within-LDA Holm p=0.0153), but this is an exploratory decoder sensitivity result. The primary logistic comparison does not establish that difference.

The first-50-ms comparison changes the highest-scoring segment to outcome to trial end. In particular, the first 50 ms after stimulus are near chance even though the complete stimulus-to-outcome phase decodes well. This supports a distinction between early onset information and information accumulated over a full phase; these measurements do not isolate exposure, timing and neural dynamics from one another.

Shrinkage LDA (equal priors, automatic shrinkage) tests another linear decoder. One mean-rate bin per phase tests dependence on within-phase temporal patterns. The fixed-exposure control uses the first 50 ms of every segment, split into four 12.5-ms bins, on the same eligible trials across segments. It removes unequal neural exposure but samples only segment onsets; it does not establish a confound-free full-segment effect.

The fixed-window control retains 10,265 trials; 4 additional trials have a phase shorter than 50 ms. Timing-only features are the log duration of the corresponding segment; they reveal decodability from task timing without spikes. One within-outer-block label shuffle per mouse is a diagnostic only, not a permutation significance test. Label shuffles preserve each block's class counts and are shared across segments.

Area-specific full-phase logistic decoders are exploratory and use all neurons available in that area, held constant across segments. They do not provide a neuron-count-matched comparison between areas.

![Area-specific decoding](per_area_decoding.png)

## Interpretation and limits

In every retained trial, C=2 exactly when A equals B, and C=0 when A differs from B. C is therefore determined jointly by these recorded labels; this analysis does not isolate a neural representation unique to C.

The answer identifies a coarse task phase, not an exact latency or the causal origin of C information. Four-bin phase warping gives unequal physical bin widths; rate normalization does not remove duration-dependent variance or behavior/timing correlations. C can covary with A, B, outcomes and movements; the exported A/B/C contingency table documents label associations but no conditional or causal attribution is made. All recorded neurons may overrepresent areas with more units. A 30-s cap and exclusion of malformed timestamps restrict the trial population. C=1 remains outside the reported decoding claim.

The secondary variant results, ROC AUC and area analyses are sensitivity analyses; their contrasts are exported with Holm adjustment within each set of three, without a global correction across exploratory analyses. Only the full-phase, all-unit logistic balanced-accuracy family defines the primary conclusion. A single shuffle is insufficient for a formal above-chance claim.

## Reproduction and audit

Run `python q12_analysis.py`, then `python build_q12_notebook.py`. Q12.ipynb displays the saved report, figures, tables and held-out predictions; set RECOMPUTE=True to rerun. Inputs are read only. CSVs include source trial rows, QC, class counts, durations, all held-out segment predictions, inner-fold selections, per-mouse metrics, paired comparisons and SHA-256 input hashes. configuration.json records settings, versions and source hashes. The implementation depends on q11_analysis.py only for discovery, interval features and blocked splitting; it does not use its A-label loader or results.

Balanced accuracy is mean class recall ([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)). Inner selection and outer evaluation follow [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
