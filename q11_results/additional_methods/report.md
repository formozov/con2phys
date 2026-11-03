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

![Additional methods](method_comparison.png)

References: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [shrinkage LDA](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html), [discrete MI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html). MI implementation is validated against sklearn's estimator, converting nats to bits.
