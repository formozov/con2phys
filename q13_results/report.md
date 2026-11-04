# Q13: In which brain area is neural activity most dimensional?

**Area 1 has the highest mean participation ratio and exceeds both other areas in the primary paired tests.**

Primary estimate: total spike-count covariance during **[stim_start, outcome)**, 20-ms bins, exactly **5 neurons per area**, equal weight per retained trial, and equal weight per mouse. Units are effective linear dimensions (dimensionless).

| Brain area | Mean PR | Mouse-bootstrap 95% CI | Mice |
|---|---:|---:|---:|
| Area 1 | 3.681 | 3.455 to 3.893 | 18 |
| Area 2 | 2.878 | 2.717 to 3.027 | 18 |
| Area 3 | 3.178 | 2.970 to 3.366 | 18 |

| Paired contrast | Mean PR difference | 95% CI | Exact p | Holm p |
|---|---:|---:|---:|---:|
| Area 1 minus 2 | 0.803 | 0.573 to 1.043 | 1.52588e-05 | 4.57764e-05 |
| Area 1 minus 3 | 0.503 | 0.175 to 0.827 | 0.00987244 | 0.0197449 |
| Area 2 minus 3 | -0.300 | -0.528 to -0.066 | 0.0252991 | 0.0252991 |

![Dimensionality comparisons](dimensionality.png)

## Using larger recorded populations

The five-neuron comparison remains the original primary analysis. The following requested extensions are exploratory and keep the same trial QC and equal-trial weighting. All four physical bin widths (10, 20, 50, 100 ms) are analyzed.

### 1. Match counts separately within each mouse

For each mouse use N_mouse = min(N_area1, N_area2, N_area3), ranging from 5 to 32 neurons. All 18 mice remain paired, but the target population size varies across mice. Each area contributes 100 random subsets; areas at their full size have identical subsets. This estimates an average over the observed mouse-specific population sizes, not PR at one common N.

| Area | Mean PR at mouse-specific N | 95% mouse CI |
|---|---:|---:|
| 1 | 9.983 | 7.810 to 12.280 |
| 2 | 5.707 | 4.770 to 6.655 |
| 3 | 6.480 | 5.369 to 7.644 |

The original paired_comparisons.csv contains the within-mouse-min contrasts (n_setting=within_mouse_min), with Holm correction within each bin-width family.

### 2. Individual dimensionality curves PR(N)

Every integer N from 3 to the full recorded area count is evaluated in each mouse-area, using 100 random subsets unless N equals the full count (one unique population). The same subset seed is reused across bin widths and agrees with the existing fixed-N analysis. Every recorded neuron enters its full-population endpoint. No neurons from different mice are concatenated.

population_curves.csv gives means, subset spread (SD and 2.5–97.5% quantiles), undefined-subset counts and unique neuron coverage. Subset quantiles describe variability between neuron samples and are not confidence intervals across mice. Individual curves are the main display. For pooled curves, each N uses only mice that support N in all three areas; cohort IDs and counts are exported. The separate fixed-all-18 cohort ends at N=5. Changing-cohort curves must not be interpreted as pure within-population scaling.

### 3. All-neuron covariance-moment standardization

All recorded neurons in a mouse-area contribute to three moments of the weighted covariance matrix: A = mean_i C_ii^2; B = mean_(i!=j) C_ii C_jj; G = mean_(i!=j) C_ij^2. Ordered off-diagonal pairs are used. The finite-population moment prediction is:

**D_moment(N) = [A + (N−1) B] / [A + (N−1) G].**

For uniform subsets of N neurons from the recorded M neurons, E[(tr C_subset)^2] = N A + N(N−1) B and E[tr(C_subset^2)] = N A + N(N−1) G. Thus the prediction is the exact ratio of these expectations for N<=M, rather than E[PR_subset]. These two estimands differ, particularly for small N and heterogeneous variances. The model equals the directly observed PR at N=M by identity; that equality is not independent validation.

When N exceeds the recorded M, retaining the same moments is an extrapolation that assumes representative recorded neurons and stable pair statistics. References N=5,10,20,30 are evaluated for all 18 mice; extrapolation flags and factors are exported. This does not estimate anatomical network size, correct spike noise, or debias finite temporal samples. The formula is a finite-population refinement derived here from covariance-moment identities; the general strategy is described in [Strong and localized recurrence controls the dimensionality of neural activity across brain areas](https://www.nature.com/articles/s41593-026-02395-w). It is not a direct implementation of that paper's temporal bias correction.

| Reference N (20 ms) | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] | Extrapolated mice, areas 1/2/3 |
|---|---|---|---|---|
| 5 | 3.502 [3.161, 3.795] | 2.490 [2.210, 2.755] | 2.931 [2.646, 3.193] | 0 / 0 / 0 |
| 10 | 6.598 [5.834, 7.255] | 4.276 [3.675, 4.842] | 5.149 [4.488, 5.750] | 0 / 2 / 2 |
| 20 | 12.687 [11.087, 14.070] | 7.628 [6.446, 8.733] | 9.097 [7.688, 10.392] | 5 / 4 / 14 |
| 30 | 18.645 [16.236, 20.746] | 10.740 [9.018, 12.337] | 12.552 [10.424, 14.539] | 7 / 11 / 16 |

#### Calibration on disjoint neuron subsets

For 100 random neuron splits per mouse-area, estimate moments from one half and predict the observed PR of the disjoint other half. Export neuron IDs for both halves to verify disjointness. This tests transfer across neurons; both halves share time samples, so it is not held-out-trial validation or a test of extrapolation beyond the recorded population. It also reflects the ratio-of-moments versus mean-PR distinction. Small populations give noisy half-split calibrations.

At 20 ms, the median across mouse-areas of their median absolute relative prediction error is 19.9%; the largest mouse-area median is 171.9%. These diagnostics quantify model sensitivity and are not a universal accuracy guarantee.

model_validation.csv contains all split predictions; model_validation_summary.csv reports each mouse-area's errors. Compare predicted curves to observed subsampling means over the supported range. Reference estimates are secondary; a large extrapolation factor or poor split prediction should reduce confidence in that mouse-area's standardized value.

Group intervals and paired tests use 10,000 paired mouse resamples and exact sign flips, conditional on the observed covariance estimates. Model families are corrected across their three area contrasts separately at each reference N and bin width; there is no global multiplicity correction. These intervals do not incorporate full within-mouse trial or covariance-estimation uncertainty. No confidence claim is made for an unobserved whole brain area.

![Larger-population comparisons](population_extension.png)

## Task intervals and segment meaning

The supplied data_structure.pdf identifies 18 mice, three simultaneously recorded anonymous brain areas, single-unit spikes and LFPs. The timestamps are in seconds and aligned to electrophysiology. Anatomical identities, stimulus offsets, movement events and detailed task rules are deliberately not supplied. Area numbers must not be assigned anatomical names.

- `[trial_start, stim_start)`: pre-stimulus foreperiod; described for timing context, excluded from Q13 covariance.
- `[stim_start, outcome)`: the complete analysis interval, from stimulus presentation until reward or punishment time. It can include sensory processing, behavior and waiting, but those components cannot be separated from the supplied events. Stimulus onset does not imply the stimulus remains on throughout this interval.
- `[outcome, trial_end)`: post-outcome period; excluded, including the outcome timestamp itself.
- Early, middle and late thirds split each retained stimulus-to-outcome interval by relative time. These are descriptive partitions, not identified behavioral stages. Each third is binned separately at 20 ms.

Primary interval-duration summaries (pooled trials, descriptive only):

| Interval | Median (s) | IQR (s) | Range (s) |
|---|---:|---:|---:|
| Foreperiod | 0.685 | 0.562 to 1.272 | 0.044 to 15.382 |
| Stimulus to outcome | 0.382 | 0.278 to 0.687 | 0.101 to 29.890 |
| Post outcome | 1.069 | 1.058 to 1.112 | 1.031 to 15.101 |

![Timing and spectra](intervals_and_spectra.png)

## Inclusion and binning

Analyzed 18 mice with 10,219 primary trials out of 10,373 rows. Timing-valid uncapped trials of at least 100 ms: 10,311. No A/B/C label or firing-rate threshold is used for selection.

Timing validity requires finite strictly increasing events, unique trial starts and stimulus times, no overlap with the next distinct trial start, and the whole trial within the observed spike span. The observed spike span is a conservative recording-coverage proxy, not a hardware acquisition boundary. The primary analysis follows the earlier questions by requiring every task phase to be at most 30 s. An uncapped sensitivity includes long but otherwise timing-valid trials. A common minimum stimulus-to-outcome duration of 100 ms permits all tested bin widths on the same trials. These criteria are fixed before area comparison.

First-failure timing QC: ok: 10,361, invalid_event_order: 6, nonfinite_event: 6.
Among timing-valid rows, 92 fail the 30-s cap; among timing-valid capped rows, 50 fail the 100-ms minimum. C-label retention is tabulated in trial_category_counts.csv.

Each trial supplies contiguous complete bins of exactly 10, 20, 50 or 100 ms from stimulus onset. Incomplete tails shorter than one bin are discarded, never padded or stretched. Both bin edges use left search insertion: a spike at the left edge is included; a spike at the right edge is excluded. Bins never cross the outcome, an inter-trial interval or a third boundary. All areas use exactly the same observations within each setting. No smoothing or baseline subtraction is applied. Counts and rates give identical PR for fixed-width bins because the common scale cancels.

## Covariance and participation ratio

For bin-by-neuron activity X, center each neuron by its weighted mean. For trial t with B_t complete bins, use weight w_tb = 1/(T B_t). Then C = sum_tb w_tb (x_tb - mu)(x_tb - mu)^T. Each trial has total weight 1/T regardless of its duration. The population covariance divisor is used; any common scalar divisor cancels from PR.

**PR = (sum_i lambda_i)^2 / sum_i lambda_i^2 = (tr C)^2 / tr(C^2)**, where lambda_i are covariance eigenvalues. PR is 1 for rank-one activity and N for equal variance in N orthogonal directions. An entirely constant population has undefined PR and is recorded as NaN. Constant neurons contribute zero variance and remain in the nominated population; the correlation control uses zero rows/columns for them.

This is total observed linear dimensionality, combining task-locked changes, trial variability and spike-count noise. It is not a nonlinear intrinsic dimension, a noise-corrected latent dimension, or a measure of information about a particular task variable. Independent spike noise can increase PR. The covariance is centered across the selected segment; no trial average is subtracted.

## Neuron and observation controls

Primary: draw 100 subsets without replacement within each mouse-area, with exactly 5 neurons per subset, using seed 13. Average PR across subsets before inference. Five is the largest fixed count available in every mouse-area. Subset repeats are Monte Carlo integration over recorded units, not independent biological replicates. The same subset sequence is reused across bin widths, scalings and segment settings. subset_units.csv records every sampled cluster ID.

Count sensitivity uses 3, 5, 10 and 20 neurons, restricting each setting to mice with enough units in all three areas. Larger-count curves change the cohort and cannot establish a pure neuron-count effect; cohort membership is exported. A further setting matches the minimum area count separately within each mouse. The all-neuron setting is descriptive and confounded by different recorded unit counts; PR/N alone does not remove that confound.

Additional controls at 20 ms and N=5: square-root counts reduce large-rate variance dominance; correlation covariance standardizes each nonconstant neuron; time-weighted covariance gives each bin equal weight; a 500-bin time-weighted control uses exactly 500 shared observations per mouse; and uncapped trial-weighted covariance checks the 30-s cap. These define different estimands. Correlation PR especially can be inflated by sparse independent noise and is not a replacement for the primary result. The 500-bin control is one fixed random bin sample per mouse, not a trial-resampling uncertainty estimate.

## Sensitivity results

| Variant | Segment | Bin (ms) | Neurons | Mice | Largest mean | Area 1 / 2 / 3 PR |
|---|---|---:|---|---:|---|---|
| correlation_trial_weighted | full | 20 | 5 | 18 | Area 1 | 4.965 / 4.888 / 4.805 |
| counts_500bins_time_weighted | full | 20 | 5 | 18 | Area 1 | 3.713 / 2.952 / 3.197 |
| counts_time_weighted | full | 20 | 5 | 18 | Area 1 | 3.791 / 3.034 / 3.281 |
| counts_trial_weighted | early | 20 | 5 | 18 | Area 1 | 3.663 / 2.773 / 3.293 |
| counts_trial_weighted | full | 10 | 5 | 18 | Area 1 | 3.715 / 2.863 / 3.217 |
| counts_trial_weighted | full | 10 | within_mouse_min | 18 | Area 1 | 10.187 / 5.972 / 7.070 |
| counts_trial_weighted | full | 20 | 10 | 14 | Area 1 | 7.079 / 4.832 / 5.067 |
| counts_trial_weighted | full | 20 | 20 | 4 | Area 1 | 13.328 / 5.938 / 7.225 |
| counts_trial_weighted | full | 20 | 3 | 18 | Area 1 | 2.367 / 1.975 / 2.160 |
| counts_trial_weighted | full | 20 | 5 | 18 | Area 1 | 3.681 / 2.878 / 3.178 |
| counts_trial_weighted | full | 20 | all | 18 | Area 1 | 22.106 / 9.225 / 7.559 |
| counts_trial_weighted | full | 20 | within_mouse_min | 18 | Area 1 | 9.983 / 5.707 / 6.480 |
| counts_trial_weighted | full | 50 | 5 | 18 | Area 1 | 3.577 / 2.815 / 3.029 |
| counts_trial_weighted | full | 50 | within_mouse_min | 18 | Area 1 | 9.321 / 5.046 / 5.480 |
| counts_trial_weighted | full | 100 | 5 | 18 | Area 1 | 3.500 / 2.707 / 2.942 |
| counts_trial_weighted | full | 100 | within_mouse_min | 18 | Area 1 | 8.815 / 4.429 / 4.953 |
| counts_trial_weighted | late | 20 | 5 | 18 | Area 1 | 3.618 / 2.924 / 3.010 |
| counts_trial_weighted | middle | 20 | 5 | 18 | Area 1 | 3.659 / 2.832 / 3.119 |
| counts_uncapped_trial_weighted | full | 20 | 5 | 18 | Area 1 | 3.686 / 2.884 / 3.181 |
| sqrt_trial_weighted | full | 20 | 5 | 18 | Area 1 | 3.878 / 3.008 / 3.374 |

## Statistical interpretation and limits

Mice are the independent units. Paired exact two-sided sign-flip tests enumerate all mouse sign assignments; the test assumes independent mice and sign exchangeability of within-mouse differences under the null. Holm correction covers the three primary area contrasts. Percentile 95% intervals use 10,000 paired mouse resamples, conditional on the observed trials and subset integration. Trials, bins and sampled subsets do not increase the biological sample size. Secondary comparisons receive Holm correction within each three-area family but are exploratory, without correction across all sensitivity settings.

A descriptive maximum is distinguished from a unique supported winner. Any winner applies to the stated population, representation and timescale. Different scale controls may change the answer; the sensitivity table must be read alongside the primary estimate. Finite sampling and temporal autocorrelation can bias covariance eigenvalues. Matching neurons and a fixed-bin-count control reduce sampling differences but do not recover the dimensionality of an entire brain area or eliminate noise and firing-rate confounds. The observed-subset analyses make no extrapolation. The secondary moment model explicitly labels reference sizes above recorded counts as extrapolations.

## Reproduction and provenance

Run `python q13_analysis.py`, then `python build_q13_notebook.py`. Set `--data` and `--out` to override locations. Q13.ipynb includes executed results and can rerun the analysis with RECOMPUTE=True. The standalone interactive webpage is q13_site/dist/index.html and works offline. Outputs include per-repeat/per-mouse scores, paired comparisons, eigenvalue fractions, trial/bin/unit QC, sampled cluster IDs, software versions and SHA-256 hashes. Raw inputs and previous question results are unchanged.

Method references: [Gao et al., A theory of multineuronal dimensionality, dynamics and measurement](https://ganguli-gang.stanford.edu/pdf/17.theory.measurement.pdf); [Mazzucato et al., Stimuli Reduce the Dimensionality of Cortical Activity](https://pmc.ncbi.nlm.nih.gov/articles/PMC4756130/). These support the PR definition and its ensemble-size dependence; the analysis choices above are specific to this dataset.
