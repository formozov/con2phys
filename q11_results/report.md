# Q11 report: Which brain area contains most information about variable A?

**No uniquely superior area is established.** Area 3 has the highest mean primary decoding score, but does not significantly exceed both alternatives.

The analysis excludes inter-trial intervals. The temporal representation is selected in training data; the reported result uses held-out trials. Here, information means cross-validated neural decoding performance, not the total Shannon mutual information in the brain area.

## Quantitative answer

Primary metric: balanced accuracy, the mean recall for A=0 and A=1; chance is 50%. Mice receive equal weight. Intervals are 95% percentile intervals from 10,000 paired whole-mouse bootstrap samples, conditional on the fitted decoding procedure.

| Brain area | Mean | 95% CI | Units | Mice |
|---|---:|---:|---|---:|
| Area 1 | 82.23 | 78.12 to 86.24 | % balanced accuracy | 18 |
| Area 2 | 79.42 | 74.27 to 84.48 | % balanced accuracy | 18 |
| Area 3 | 84.42 | 81.12 to 87.46 | % balanced accuracy | 18 |

Paired area differences (percentage points); exact two-sided sign-flip tests across mice, with Holm correction across the three primary comparisons:

| Contrast | Difference | 95% CI | Holm p |
|---|---:|---:|---:|
| Area 1 minus 2 | 2.81 | -1.61 to 7.83 | 0.27219 |
| Area 1 minus 3 | -2.19 | -4.73 to 0.24 | 0.21519 |
| Area 2 minus 3 | -5.00 | -9.46 to -0.90 | 0.113 |

Secondary predictive information scores under an artificial balanced class prior (not total neural mutual information):

| Brain area | Mean log-score gain | 95% CI | Units |
|---|---:|---:|---|
| Area 1 | 0.443 | 0.340 to 0.544 | bits per trial, balanced prior |
| Area 2 | 0.226 | -0.107 to 0.471 | bits per trial, balanced prior |
| Area 3 | 0.380 | 0.231 to 0.510 | bits per trial, balanced prior |

The mean ordering depends on the scoring rule: log-score gain depends on probabilistic calibration as well as separability. This is another reason not to equate the highest balanced-accuracy estimate with a definitive ranking of total neural information.

## Data and exclusions

Read 18 numeric recording folders (one recording per mouse, following the existing repository convention). Retained 10269 of 10373 trial rows. Area IDs 1-3 are anonymized; anatomical names are unavailable.

All four event times must be finite and strictly increasing. Trials must have binary A, unique trial/stimulus starts, lie inside the observed spike span, end no later than the next trial starts, and have no phase longer than 30 seconds. The duration cap is a conservative, label-independent protection against malformed timestamps and changes the analyzed population. No clock shifts or timestamp repairs are invented. Full exclusion reasons and source row numbers are exported.

- ok: 10269
- phase_longer_than_cap: 92
- invalid_event_order: 6
- nonfinite_event: 6

The retained A=0 fraction ranges from 5.1% to 37.1% across mice. Ordinary accuracy would be misleading. The matched analysis uses 5-32 neurons per area in each mouse, the smallest area population in that recording; five seeded subsets are averaged. Units are selected without using A; silent neurons remain and training scaling handles constant features.

## Analysis

1. Divide each valid trial into trial start to stimulus (foreperiod), stimulus to outcome, and outcome to trial end. Subdivide each phase into four equal relative-time bins. Count spikes in half-open [left,right) bins, divide by exact bin duration, and take square roots of firing rates. Each spike used belongs to a valid trial. No ITI samples, padding, smoothing or adjacent-trial concatenation enter the features.
2. Candidate representations are each of the three phases separately and their concatenation (all phases). This covers the entire valid trial and permits information distributed across phases. It does not exhaust every possible sliding window or nonlinear temporal code.
3. Fit a training-standardized linear logistic decoder (C=0.1, balanced class weights). Five chronological outer test blocks are shared across areas. Remove the immediately neighboring retained trial on either side of each held-out block from training. This is blocked interpolation across the recording, not a forecast into a new session.
4. Inside each outer training set, use three chronological validation blocks with the same neighbor purge to select the representation with highest pooled inner held-out balanced accuracy. Select separately per mouse, area and subset. Refit on outer training trials and predict the untouched outer block. No test labels select the phase, features, scaling, threshold or hyperparameters. C=0.1 and probability threshold 0.5 are fixed in advance.
5. Compute each subset's balanced accuracy from all outer held-out predictions; average five subset scores within mouse/area, then average mice. Subsets, folds and neurons are not independent statistical replicates. Exact paired sign-flip tests assume exchangeable area labels (or symmetric paired differences) under the null. Bootstrap intervals use mice as independent sampling units.

The phase-specific scores and selection frequencies are descriptive. Taking the maximum of those outer scores would reintroduce selection bias; it is not the primary estimator. The only confirmatory family is the three primary balanced-accuracy area contrasts. Other tables are sensitivity analyses.

## Sensitivity analyses and controls

| Analysis | Area 1 | Area 2 | Area 3 |
|---|---:|---:|---:|
| Matched neurons, nested selection | 82.23% | 79.42% | 84.42% |
| All recorded neurons | 89.01% | 83.54% | 85.41% |
| One firing-rate bin per phase | 73.86% | 73.61% | 79.88% |
| Fixed first 50 ms of each phase | 58.98% | 58.77% | 63.55% |
| Phase durations only | 99.96% | 99.96% | 99.96% |
| One shuffled-label diagnostic | 49.51% | 49.81% | 49.42% |

The all-neuron analysis measures information available in the recorded population and is affected by unequal sampling. The phase-mean analysis checks dependence on within-phase temporal resolution (three matched subsets). Timing-only models use log phase duration with the same nested procedure and are identical across areas. Duration is excluded as an explicit neural feature, but rate estimation and time warping still depend on it. Timing decoding is therefore a confound diagnostic, not a subtraction or estimate of unique neural information.

**Timing is a major interpretive limitation:** durations alone decode A at nearly 100%. Consequently, variable-duration neural decoding cannot establish information unique to neural activity beyond trial timing. The fixed-exposure check uses only the first 50 ms of each phase, in four fixed 12.5-ms bins, with three matched subsets and the same nested temporal choice. It retains 10265 trials after additionally excluding 4 trials with a phase shorter than 50 ms. This removes variable exposure from those features, but samples only a short part of each phase and cannot rule out neural information later in the trial. The control was added after inspecting the timing result and is exploratory.

One independently shuffled A sequence per mouse is run through the complete nested procedure on one matched subset, with identical shuffled labels across areas. This is a pipeline sanity check, not a permutation significance test or an exhaustive null distribution. Its uncertainty is across mice. No above-chance p-value is claimed from this single shuffle.

Secondary ROC AUC and balanced-prior predictive log gain are exported. Log gain equals 1 plus the mean class-balanced log2 probability of the correct label; zero corresponds to an uninformative 0.5 prediction and negative values are possible for poor probabilities. It is an out-of-sample variational lower-bound estimate for a balanced-prior decoding problem, not a plug-in estimate of the full neural mutual information under the observed class prior.

## Interpretation and limits

The conclusion is specific to spike-based linear decoding, the sampled neurons, the retained trials, and this temporal search. No LFP analysis or causal claim is made. A more powerful nonlinear model or finer temporal search could produce a different ordering. Paired mouse bootstrap intervals do not include all within-recording fitting or neuron-sampling uncertainty; five subset repeats only reduce sampling variability. Temporal blocking and a one-trial purge reduce nearby-trial leakage but do not remove long-range drift or behavior confounds.

The mean majority-label prediction of A from B alone is 81.2% across mice, and from C alone is 80.3% (descriptive in-sample association, not validated decoding). See label_associations.csv for contingencies. Information about A can reflect stimulus, action, outcome, timing, or another correlated variable; this analysis does not isolate A uniquely after conditioning on B, C and behavior.

The strongest area may exploit different phases in different mice. All-phase concatenation is available as a candidate to avoid forcing a single short segment. The exact identity of variable A and anatomical names cannot be inferred from the anonymized files.

## Reproduction and outputs

Run `python q11_analysis.py` and `python build_q11_notebook.py` from the repository root. Set `--data` or `--out` on the analysis script to use another dataset/output path. Q11.ipynb displays the computed results and can recompute them with RECOMPUTE=True. Raw files and previous-question results are read only. input_manifest.csv records SHA-256 hashes; configuration.json records software and analysis settings. trial_qc.csv, recording_qc.csv, fixed_window_qc.csv, fixed_window_trials.csv, subset_units.csv, fold_selections.csv, held_out_predictions.csv, repeat_scores.csv, per_mouse.csv, area_summary.csv and paired_comparisons.csv support audit and reuse.

![Primary decoding and temporal selection](decoding_summary.png)

![Sensitivity analyses and controls](controls.png)

## Method references

- [scikit-learn: nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
- [scikit-learn: balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html).

## Additional methods: mutual information, SVM and LDA

These are additional exploratory analyses; the original logistic analysis above is preserved. All methods use the original trial exclusions, matched neuron subsets, chronological folds and one-neighbor purge. Inter-trial activity is excluded.

### Population decoding: SVM and LDA

SVM uses an RBF kernel, gamma='scale', balanced class weights and C in {0.1, 1, 10}. C and temporal representation are jointly selected using three inner chronological folds, separately in each of five outer folds. Training-only scaling and removal of constant training features precede fitting. No SVM probability calibration is used; decisions use margin >=0.

LDA uses the lsqr solver, automatic covariance shrinkage and equal class priors. It uses the same training-only preprocessing, nested temporal choice, held-out folds and threshold at log posterior odds >=0. Matched analyses average five neuron subsets; fixed-window analyses average three. Each shuffled-label diagnostic reruns the full nested pipeline on one subset.

| Method | Exposure | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] |
|---|---|---:|---:|---:|
| SVM_RBF | matched | 83.30% [79.29, 87.16] | 77.53% [72.69, 82.26] | 82.91% [80.10, 85.78] |
| SVM_RBF | fixed_50ms | 55.81% [52.40, 59.50] | 57.09% [53.59, 60.96] | 61.21% [56.24, 66.25] |
| SVM_RBF | shuffled_labels | 49.93% [48.68, 50.94] | 49.39% [48.72, 50.00] | 49.48% [48.56, 50.35] |
| LDA_shrinkage | matched | 82.91% [78.58, 87.15] | 79.47% [74.27, 84.46] | 84.81% [81.24, 88.00] |
| LDA_shrinkage | fixed_50ms | 60.07% [56.13, 64.22] | 59.29% [54.93, 63.93] | 65.72% [60.09, 71.38] |
| LDA_shrinkage | shuffled_labels | 50.45% [48.98, 51.90] | 50.55% [49.18, 51.86] | 50.56% [48.86, 52.20] |

### Direct mutual information

For each neuron, calculate its mean firing rate separately in each phase. Round rates to micro-Hz precision to preserve ties despite floating timestamp arithmetic. Use training-fold quartiles to discretize each phase rate into at most four response categories, then apply those cut points to held-out trials. Tied quantiles collapse; there is no random jitter. Form a joint three-phase response (at most 64 states per neuron). This covers the entire trial without selecting the highest observed phase MI. Phase-specific MI is also exported as a descriptive analysis.

Compute empirical I(A;response) under each mouse's observed class prior, in bits. Average MI over matched neurons and five subsets (three subsets for fixed windows), then equally over mice. The area statistic is **average single-neuron information, not joint population information**. It cannot capture population synergy and should not be directly equated with decoder accuracy or summed to obtain population MI.

Subtract each neuron's mean MI from 200 independent A shuffles within each chronological outer block. The same shuffled labels are shared across neurons and areas. This permutation-excess MI corrects the observed null baseline, including chance associations from sparse response tables; it is not generally unbiased under the alternative. Negative estimates are retained. Within-block shuffling assumes exchangeability inside each block and does not fully preserve serial label dependencies or remove timing confounds. The discretization itself is label independent.

| Exposure | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] | Units |
|---|---:|---:|---:|---|
| matched | 0.0274 [0.0186, 0.0397] | 0.0332 [0.0182, 0.0565] | 0.0499 [0.0394, 0.0618] | bits/neuron per trial, observed prior |
| fixed_50ms | 0.0024 [0.0009, 0.0046] | 0.0019 [0.0008, 0.0032] | 0.0047 [0.0027, 0.0072] | bits/neuron per trial, observed prior |

### Paired comparisons and interpretation

Confidence intervals use 10,000 paired mouse bootstraps. Exact paired sign-flip tests compare areas. For each exposure separately, Holm correction covers all nine additional contrasts: three area pairs for SVM balanced accuracy, LDA balanced accuracy, and all-phase permutation-excess single-neuron MI. Fixed windows are an exploratory sensitivity analysis, not independent confirmation. Unadjusted confidence intervals need not agree with multiplicity-adjusted significance. The decoder and MI analyses answer different operational questions.

| Method | Exposure | Contrast | Difference | Holm p (9 contrasts) |
|---|---|---|---:|---:|
| LDA_shrinkage | fixed_50ms | 1 minus 2 | 0.7845 pp | 1 |
| LDA_shrinkage | fixed_50ms | 1 minus 3 | -5.6499 pp | 0.43104 |
| LDA_shrinkage | fixed_50ms | 2 minus 3 | -6.4344 pp | 0.039856 |
| LDA_shrinkage | matched | 1 minus 2 | 3.4427 pp | 0.65032 |
| LDA_shrinkage | matched | 1 minus 3 | -1.9010 pp | 0.56314 |
| LDA_shrinkage | matched | 2 minus 3 | -5.3437 pp | 0.31104 |
| SVM_RBF | fixed_50ms | 1 minus 2 | -1.2758 pp | 1 |
| SVM_RBF | fixed_50ms | 1 minus 3 | -5.4004 pp | 0.43104 |
| SVM_RBF | fixed_50ms | 2 minus 3 | -4.1246 pp | 0.43104 |
| SVM_RBF | matched | 1 minus 2 | 5.7699 pp | 0.38009 |
| SVM_RBF | matched | 1 minus 3 | 0.3929 pp | 0.89134 |
| SVM_RBF | matched | 2 minus 3 | -5.3770 pp | 0.38009 |
| direct_MI | fixed_50ms | 1 minus 2 | 0.0005 bits/neuron | 1 |
| direct_MI | fixed_50ms | 1 minus 3 | -0.0024 bits/neuron | 0.62164 |
| direct_MI | fixed_50ms | 2 minus 3 | -0.0028 bits/neuron | 0.011742 |
| direct_MI | matched | 1 minus 2 | -0.0058 bits/neuron | 0.89134 |
| direct_MI | matched | 1 minus 3 | -0.0226 bits/neuron | 0.00013733 |
| direct_MI | matched | 2 minus 3 | -0.0167 bits/neuron | 0.38009 |

- SVM_RBF, matched: area 1 has the highest mean; no uniquely superior area is established after correction.
- SVM_RBF, fixed_50ms: area 3 has the highest mean; no uniquely superior area is established after correction.
- LDA_shrinkage, matched: area 3 has the highest mean; no uniquely superior area is established after correction.
- LDA_shrinkage, fixed_50ms: area 3 has the highest mean; no uniquely superior area is established after correction.
- direct_MI, matched: area 3 has the highest mean; no uniquely superior area is established after correction.
- direct_MI, fixed_50ms: area 3 has the highest mean; no uniquely superior area is established after correction.

The full-phase analysis still depends on variable exposure and phase timing. The fixed control uses only the first 50 ms of each phase; it removes exposure variation but can miss later information. Neither analysis establishes information unique to A after conditioning on timing, B, C or behavior. Because phase durations almost perfectly predict A, timing remains a major interpretive limitation. Direct MI is sensitive to discretization, response-table sparsity and the observed class imbalance; it is not a model-free estimate of all information available in an area.

### Reproduction and artifacts

Run `python q11_methods.py`, then `python build_q11_notebook.py`. Existing per-mouse checkpoints are reused only when code, settings, inputs and software match; use --force to recompute. Results are in q11_results/additional_methods, including raw/null/excess per-neuron MI, repeat scores, per-mouse summaries, paired contrasts, SVM C/phase choices, neuron IDs, held-out margins and source trial rows. configuration.json records versions, hashes and settings. The main report and notebook include these additions.

![Additional methods](additional_methods/method_comparison.png)

References: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [shrinkage LDA](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html), [discrete MI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html). MI implementation is validated against sklearn's estimator, converting nats to bits.
