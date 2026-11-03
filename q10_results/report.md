# Q10: Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

**Q10: Not enough reliable exponential-decay evidence to identify a shortest area.** At least one pooled classical fit or its bootstrap interval fails the prespecified quality criteria.

Areas are anonymized as 1, 2 and 3 in the supplied metadata. Anatomical names cannot be inferred from the ranking. All timescales below are in **milliseconds**.

## Quantitative answer

Classical area 1: **90.0 ms** (95% CI 71.3-117.7); area 3: **79.5 ms** (95% CI 66.1-93.9). Their paired area 1 minus area 3 difference is 10.5 ms (95% CI -12.2 to 40.7). Area 2's raw fitted tau is 2000 ms (R2=0.133; tau_boundary); a boundary value is not a valid timescale estimate.

| method    |   brain_area |   n_mice |   tau_ms |   ci_low_ms |   ci_high_ms |    r2 | reason       |   bootstrap_valid_fraction |
|:----------|-------------:|---------:|---------:|------------:|-------------:|------:|:-------------|---------------------------:|
| PCA_PC1   |            1 |       17 |  203.830 |     nan     |      nan     | 0.752 | ok           |                      0.793 |
| PCA_PC1   |            2 |       17 |  nan     |     nan     |      nan     | 0.880 | tau_boundary |                      0.373 |
| PCA_PC1   |            3 |       17 |   86.190 |      50.188 |      143.835 | 0.935 | ok           |                      1.000 |
| PCA_top3  |            1 |       17 |   78.463 |      31.093 |      194.318 | 0.916 | ok           |                      0.999 |
| PCA_top3  |            2 |       17 |  nan     |     nan     |      nan     | 0.948 | tau_boundary |                      0.068 |
| PCA_top3  |            3 |       17 |   80.407 |      55.482 |      111.942 | 0.937 | ok           |                      1.000 |
| classical |            1 |       18 |   90.027 |      71.289 |      117.698 | 0.976 | ok           |                      1.000 |
| classical |            2 |       18 |  nan     |     nan     |      nan     | 0.133 | tau_boundary |                      0.000 |
| classical |            3 |       18 |   79.480 |      66.124 |       93.925 | 0.968 | ok           |                      1.000 |

These are exponential fits to pooled autocorrelations, **not means of fitted single-neuron taus**. Classical pooling gives every eligible neuron equal weight. PCA pooling gives every mouse equal weight. CIs resample whole mice with the same draw in all areas and refit the pooled decay (2,000 draws by default). This is the direct area-specific estimate requested in Q10; a mouse-level estimate appears separately in `recording_fits.csv`.

![Area timescales](timescale_comparison.png)

## Data and baseline selection

The supplied documentation states that spike timestamps and trial events are in seconds on an aligned clock, and identifies 18 mice with simultaneous recordings in three anonymized areas. Primary baseline is **[stim_start - 0.5 s, stim_start)**, accepted only if wholly after trial_start. This operational baseline is an attentive prestimulus foreperiod, not unrestricted resting activity.

|   brain_area |   n_mice |   recorded_units |   eligible_units |   min_trials |   max_trials |
|-------------:|---------:|-----------------:|-----------------:|-------------:|-------------:|
|            1 |       18 |              649 |              592 |          390 |          993 |
|            2 |       18 |              478 |              349 |          390 |          993 |
|            3 |       18 |              322 |              283 |          390 |          993 |

Of 10373 trial rows, 9395 provide accepted 500-ms windows. Rejection reasons are exclusive, applied in the order listed below. Duplicated stimulus times retain only their first otherwise valid occurrence; overlapping baselines are discarded. Outcome and trial-end order are validated to reject malformed trial records. All areas use identical selected trials within a mouse.

| status              |   trial_rows |
|:--------------------|-------------:|
| invalid_event_order |            6 |
| nonfinite_event     |            6 |
| ok                  |         9395 |
| short_foreperiod    |          966 |

The observed global spike range supplies a conservative coverage check, not a verified acquisition start/end. Negative timestamps outside selected trials do not require shifting. The known LFP/spike-duration inconsistency in mouse 12 is irrelevant to this spike-only analysis; no LFP duration is used. `trial_qc.csv` preserves every decision for both baseline lengths. No unprovided spike-sorting quality labels are claimed.

## Primary method: classical intrinsic timescale

1. Count spikes in ten non-overlapping 50-ms bins per baseline trial. Keep neurons with baseline rate >=1 Hz, >=50 baseline spikes, and nonzero across-trial count variance in every bin. Selection is independent of decay-fit success; 1224/1449 recorded neurons pass.
2. For each neuron, correlate counts in bins i and j **across trials**, using bin-specific means and variances. Average correlations over bin pairs sharing a lag. This removes the mean trial-aligned firing profile and does not join separate trials into a continuous spike train.
3. Pool neuron autocorrelations within each area; fit **R(lag) = A exp(-lag/tau) + C** at positive lags 50-400 ms. With a fixed complete lag grid and equal lag weights, least-squares fitting the pooled mean is equivalent, for the fitted parameters, to fitting all neuron-lag observations with equal neuron weights. No spike-train pooling and no averaging of neuron-specific tau estimates occur.
4. Fit a positive amplitude and a free offset (equivalent to Murray's A[exp(-lag/tau)+B] when A>0). Profile the linear parameters over a dense log-tau grid from 5 to 2,000 ms, then refine the optimum. Require >=5 lags, R2>=0.5, positive amplitude, |C|<=1, A<=2, and no tau boundary (<=5.05 or >=1,980 ms). Failed fits remain in diagnostic files with raw parameters; accepted tau is missing. A fixed lag window makes the primary comparison reproducible; a later start at 100 ms tests sensitivity to early refractoriness/adaptation.
5. Resample mice, carrying all their neurons together, to get pooled-area CIs and paired area differences. The fitting criterion is reapplied in every draw. Intervals are reported only when >=80% of draws are valid; they are **conditional on accepted fits**, and the valid fraction is always shown. These CIs capture between-mouse sampling variation, not all uncertainty within each recording.

This follows the across-trial autocorrelation and area-level exponential approach of [Murray et al. (2014)](https://www.nature.com/articles/nn.3862), with explicit adaptations for this dataset: 500-ms stimulus-aligned baselines, a fixed lag range, explicit unit/fit QC, and mouse-cluster resampling. It is not an exact reproduction of their foreperiod lengths or fit-start selection. The Q7 ACG peak-latency feature is not reused: it is a different quantity from exponential decay tau.

![ACF fits](autocorrelation_fits.png)

## Secondary method: PCA population timescales

Split the same baseline trials into random 50% training and 50% held-out sets (fixed seed per mouse, shared across areas). For each mouse and area, subtract training-derived bin-specific mean counts; standardize each neuron by its training residual SD. Fit PCA to the training trials x bins matrix using its neuron covariance. Apply those loadings to held-out residual counts. Estimate each of the top three score autocorrelations **across held-out trials**, and fit their decays using the same lag window/model/QC as the classical method. No temporal smoothing is used; component signs do not affect ACFs.

PC1 is the prespecified population comparison. `PCA_top3` fits the pooled leading-component ACF, weighted within each mouse by the components' training explained variance normalized over PC1-3; it is not a weighted mean of component taus. Classical uses all selected trials; PCA sacrifices half for independent loading estimation. PCA preferentially describes high-variance collective modes and need not reproduce the single-neuron ordering. PCs are ordered by training variance, not by timescale, and individual PC identities need not align across mice.

PCA requires at least three neurons with variable training residuals. Primary PCA area pooling uses the same **17 common mice** in all three areas; single-component diagnostics below include every individually available mouse/area fit. The `pca_cohort` classical sensitivity uses exactly those common PCA mice and equal mouse weights, enabling a comparison with aligned cohorts and weighting.

|   brain_area |    pc |   mean_variance_explained |   valid_decay_fits |   total_fits |
|-------------:|------:|--------------------------:|-------------------:|-------------:|
|        1.000 | 1.000 |                     0.078 |              9.000 |       18.000 |
|        1.000 | 2.000 |                     0.056 |             12.000 |       18.000 |
|        1.000 | 3.000 |                     0.051 |             14.000 |       18.000 |
|        2.000 | 1.000 |                     0.170 |              4.000 |       17.000 |
|        2.000 | 2.000 |                     0.105 |              7.000 |       17.000 |
|        2.000 | 3.000 |                     0.087 |              1.000 |       17.000 |
|        3.000 | 1.000 |                     0.187 |             15.000 |       18.000 |
|        3.000 | 2.000 |                     0.111 |             12.000 |       18.000 |
|        3.000 | 3.000 |                     0.092 |             10.000 |       18.000 |

![PCA components](pca_components.png)

Pooled rankings (short to long) and sensitivity results:

The smallest **accepted point estimate** in each selected analysis is: primary/classical: area 3 (79.5 ms); bins_25ms/classical: area 1 (89.5 ms); baseline_1s/classical: area 1 (161.2 ms); primary/PCA_PC1: area 3 (86.2 ms); primary/PCA_top3: area 1 (78.5 ms). These partial rankings omit invalid fits and cannot establish a complete hierarchy. A change in the smallest accepted area across baseline/binning or component choices argues against a robust shortest-area conclusion.

| variant        | method           | ordering                 | reliable_intervals   |
|:---------------|:-----------------|:-------------------------|:---------------------|
| baseline_1s    | PCA_PC1          | unresolved (invalid fit) | False                |
| baseline_1s    | PCA_counts_PC1   | unresolved (invalid fit) | False                |
| baseline_1s    | PCA_matched5_PC1 | unresolved (invalid fit) | False                |
| baseline_1s    | PCA_top3         | unresolved (invalid fit) | False                |
| baseline_1s    | classical        | unresolved (invalid fit) | False                |
| bins_25ms      | PCA_PC1          | unresolved (invalid fit) | False                |
| bins_25ms      | PCA_counts_PC1   | unresolved (invalid fit) | False                |
| bins_25ms      | PCA_matched5_PC1 | unresolved (invalid fit) | False                |
| bins_25ms      | PCA_top3         | unresolved (invalid fit) | False                |
| bins_25ms      | classical        | unresolved (invalid fit) | False                |
| equal_mouse    | classical        | unresolved (invalid fit) | False                |
| fit_from_100ms | classical        | unresolved (invalid fit) | False                |
| pca_cohort     | classical        | unresolved (invalid fit) | False                |
| primary        | PCA_PC1          | unresolved (invalid fit) | False                |
| primary        | PCA_counts_PC1   | unresolved (invalid fit) | False                |
| primary        | PCA_matched5_PC1 | unresolved (invalid fit) | False                |
| primary        | PCA_top3         | unresolved (invalid fit) | False                |
| primary        | classical        | unresolved (invalid fit) | False                |

Within-mouse agreement is assessed only where all three areas have accepted classical and population fits. Spearman rho is descriptive with only three areas, not a well-powered independent hierarchy test; excluded mice can make this subset unrepresentative.

| method           |   complete_mice |   same_shortest_fraction |   mean_spearman_rho |
|:-----------------|----------------:|-------------------------:|--------------------:|
| PCA_PC1          |               1 |                    1.000 |               1.000 |
| PCA_counts_PC1   |               0 |                  nan     |             nan     |
| PCA_matched5_PC1 |               1 |                    1.000 |               1.000 |
| PCA_top3         |               1 |                    1.000 |               1.000 |

## Paired uncertainty and strength of the conclusion

Differences are tau(area A) - tau(area B), in ms. The 95% intervals are pointwise. Simultaneous intervals use percentile tails 0.05/6 and 1-0.05/6 (98.33% for each of three contrasts), giving an approximate Bonferroni familywise 95% comparison **within a method**. Sensitivity analyses are exploratory and are not additional confirmatory tests. A shortest-area claim requires valid primary fits, usable intervals, and simultaneous differences below zero versus both competitors.

| variant   | method    |   area_a |   area_b |   n_mice |   difference_ms |   ci_low_ms |   ci_high_ms |   simultaneous_low_ms |   simultaneous_high_ms |   bootstrap_valid_fraction |
|:----------|:----------|---------:|---------:|---------:|----------------:|------------:|-------------:|----------------------:|-----------------------:|---------------------------:|
| primary   | PCA_PC1   |        1 |        2 |       17 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.314 |
| primary   | PCA_PC1   |        1 |        3 |       17 |         117.640 |     nan     |      nan     |               nan     |                nan     |                      0.793 |
| primary   | PCA_PC1   |        2 |        3 |       17 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.373 |
| primary   | PCA_top3  |        1 |        2 |       17 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.067 |
| primary   | PCA_top3  |        1 |        3 |       17 |          -1.944 |     -66.828 |      114.016 |               -80.013 |                166.192 |                      0.999 |
| primary   | PCA_top3  |        2 |        3 |       17 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.068 |
| primary   | classical |        1 |        2 |       18 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.000 |
| primary   | classical |        1 |        3 |       18 |          10.547 |     -12.166 |       40.653 |               -17.161 |                 47.366 |                      1.000 |
| primary   | classical |        2 |        3 |       18 |         nan     |     nan     |      nan     |               nan     |                nan     |                      0.000 |

Bootstrap intervals and Bonferroni coverage are approximate, especially at n=18 and when decay fits fail. Conditioning on fit success can bias intervals; a high failure fraction is evidence against interpreting a precise tau. Failure to separate areas is not proof of equal timescales. Point estimates cannot replace uncertainty when answering Q10.

## Fit diagnostics and sensitivity

| method           |   brain_area | reason                 |   n_mouse_fits |
|:-----------------|-------------:|:-----------------------|---------------:|
| PCA_PC1          |            1 | ok                     |              9 |
| PCA_PC1          |            1 | tau_boundary           |              9 |
| PCA_PC1          |            2 | implausible_parameters |              1 |
| PCA_PC1          |            2 | ok                     |              4 |
| PCA_PC1          |            2 | poor_fit_R2            |              1 |
| PCA_PC1          |            2 | tau_boundary           |             11 |
| PCA_PC1          |            3 | ok                     |             15 |
| PCA_PC1          |            3 | tau_boundary           |              3 |
| PCA_counts_PC1   |            1 | implausible_parameters |              2 |
| PCA_counts_PC1   |            1 | ok                     |              9 |
| PCA_counts_PC1   |            1 | poor_fit_R2            |              1 |
| PCA_counts_PC1   |            1 | tau_boundary           |              6 |
| PCA_counts_PC1   |            2 | implausible_parameters |              1 |
| PCA_counts_PC1   |            2 | ok                     |              6 |
| PCA_counts_PC1   |            2 | tau_boundary           |             10 |
| PCA_counts_PC1   |            3 | ok                     |             11 |
| PCA_counts_PC1   |            3 | poor_fit_R2            |              2 |
| PCA_counts_PC1   |            3 | tau_boundary           |              5 |
| PCA_matched5_PC1 |            1 | implausible_parameters |              1 |
| PCA_matched5_PC1 |            1 | ok                     |             12 |
| PCA_matched5_PC1 |            1 | tau_boundary           |              5 |
| PCA_matched5_PC1 |            2 | ok                     |              4 |
| PCA_matched5_PC1 |            2 | poor_fit_R2            |              1 |
| PCA_matched5_PC1 |            2 | tau_boundary           |             10 |
| PCA_matched5_PC1 |            3 | ok                     |             14 |
| PCA_matched5_PC1 |            3 | poor_fit_R2            |              2 |
| PCA_matched5_PC1 |            3 | tau_boundary           |              2 |
| PCA_top3         |            1 | implausible_parameters |              1 |
| PCA_top3         |            1 | ok                     |             12 |
| PCA_top3         |            1 | tau_boundary           |              5 |
| PCA_top3         |            2 | ok                     |              4 |
| PCA_top3         |            2 | tau_boundary           |             13 |
| PCA_top3         |            3 | ok                     |             15 |
| PCA_top3         |            3 | poor_fit_R2            |              1 |
| PCA_top3         |            3 | tau_boundary           |              2 |
| classical        |            1 | ok                     |             17 |
| classical        |            1 | tau_boundary           |              1 |
| classical        |            2 | ok                     |              2 |
| classical        |            2 | tau_boundary           |             16 |
| classical        |            3 | implausible_parameters |              1 |
| classical        |            3 | ok                     |             16 |
| classical        |            3 | tau_boundary           |              1 |

Prespecified checks: 25-ms bins (same fitted lag range); 1-s baselines and lags to 800 ms (different, longer-foreperiod trial subset); omit the 50-ms lag; equal-mouse rather than equal-neuron classical pooling; count-covariance PCA without neuron standardization; and PCA with five randomly selected eligible neurons per area, averaging PC1 ACFs from five subsets. An additional cohort check repeats equal-mouse classical pooling on exactly the primary PCA cohort. Matched-five comparisons include only mice with >=5 eligible neurons in every area; their cohort size is in `area_summary.csv`. PCA variants change the estimand as well as checking robustness.

| variant        | method           |   brain_area |   tau_ms |    r2 | reason       |   bootstrap_valid_fraction |
|:---------------|:-----------------|-------------:|---------:|------:|:-------------|---------------------------:|
| baseline_1s    | PCA_PC1          |            1 |  664.720 | 0.960 | ok           |                      0.869 |
| baseline_1s    | PCA_PC1          |            2 |  nan     | 0.985 | tau_boundary |                      0.324 |
| baseline_1s    | PCA_PC1          |            3 |  195.472 | 0.923 | ok           |                      1.000 |
| baseline_1s    | PCA_counts_PC1   |            1 |  199.275 | 0.855 | ok           |                      0.919 |
| baseline_1s    | PCA_counts_PC1   |            2 |  nan     | 0.985 | tau_boundary |                      0.139 |
| baseline_1s    | PCA_counts_PC1   |            3 |  211.337 | 0.933 | ok           |                      1.000 |
| baseline_1s    | PCA_matched5_PC1 |            1 |  152.730 | 0.972 | ok           |                      1.000 |
| baseline_1s    | PCA_matched5_PC1 |            2 |  nan     | 0.983 | tau_boundary |                      0.151 |
| baseline_1s    | PCA_matched5_PC1 |            3 |  223.882 | 0.922 | ok           |                      1.000 |
| baseline_1s    | PCA_top3         |            1 |  235.717 | 0.960 | ok           |                      1.000 |
| baseline_1s    | PCA_top3         |            2 |  nan     | 0.985 | tau_boundary |                      0.215 |
| baseline_1s    | PCA_top3         |            3 |  203.231 | 0.920 | ok           |                      1.000 |
| baseline_1s    | classical        |            1 |  161.153 | 0.978 | ok           |                      1.000 |
| baseline_1s    | classical        |            2 |  nan     | 0.745 | tau_boundary |                      0.007 |
| baseline_1s    | classical        |            3 |  220.369 | 0.940 | ok           |                      1.000 |
| bins_25ms      | PCA_PC1          |            1 |  nan     | 0.574 | tau_boundary |                      0.451 |
| bins_25ms      | PCA_PC1          |            2 |  nan     | 0.872 | tau_boundary |                      0.153 |
| bins_25ms      | PCA_PC1          |            3 |  285.292 | 0.816 | ok           |                      0.942 |
| bins_25ms      | PCA_counts_PC1   |            1 |   20.565 | 0.719 | ok           |                      0.638 |
| bins_25ms      | PCA_counts_PC1   |            2 |  nan     | 0.907 | tau_boundary |                      0.019 |
| bins_25ms      | PCA_counts_PC1   |            3 |  230.013 | 0.858 | ok           |                      0.898 |
| bins_25ms      | PCA_matched5_PC1 |            1 |   98.467 | 0.945 | ok           |                      1.000 |
| bins_25ms      | PCA_matched5_PC1 |            2 |  nan     | 0.923 | tau_boundary |                      0.171 |
| bins_25ms      | PCA_matched5_PC1 |            3 |  232.579 | 0.849 | ok           |                      0.980 |
| bins_25ms      | PCA_top3         |            1 |   84.987 | 0.837 | ok           |                      0.983 |
| bins_25ms      | PCA_top3         |            2 |  nan     | 0.928 | tau_boundary |                      0.063 |
| bins_25ms      | PCA_top3         |            3 |  149.041 | 0.819 | ok           |                      1.000 |
| bins_25ms      | classical        |            1 |   89.460 | 0.964 | ok           |                      1.000 |
| bins_25ms      | classical        |            2 |  nan     | 0.724 | tau_boundary |                      0.000 |
| bins_25ms      | classical        |            3 |  118.150 | 0.909 | ok           |                      1.000 |
| fit_from_100ms | classical        |            1 |  265.854 | 0.991 | ok           |                      0.993 |
| fit_from_100ms | classical        |            2 |  nan     | 0.954 | tau_boundary |                      0.015 |
| fit_from_100ms | classical        |            3 |  155.451 | 0.923 | ok           |                      1.000 |
| primary        | PCA_PC1          |            1 |  203.830 | 0.752 | ok           |                      0.793 |
| primary        | PCA_PC1          |            2 |  nan     | 0.880 | tau_boundary |                      0.373 |
| primary        | PCA_PC1          |            3 |   86.190 | 0.935 | ok           |                      1.000 |
| primary        | PCA_counts_PC1   |            1 |   23.586 | 0.834 | ok           |                      0.602 |
| primary        | PCA_counts_PC1   |            2 |  nan     | 0.952 | tau_boundary |                      0.136 |
| primary        | PCA_counts_PC1   |            3 |   87.233 | 0.948 | ok           |                      1.000 |
| primary        | PCA_matched5_PC1 |            1 |   98.468 | 0.969 | ok           |                      1.000 |
| primary        | PCA_matched5_PC1 |            2 |  nan     | 0.868 | tau_boundary |                      0.038 |
| primary        | PCA_matched5_PC1 |            3 |   93.314 | 0.956 | ok           |                      1.000 |
| primary        | PCA_top3         |            1 |   78.463 | 0.916 | ok           |                      0.999 |
| primary        | PCA_top3         |            2 |  nan     | 0.948 | tau_boundary |                      0.068 |
| primary        | PCA_top3         |            3 |   80.407 | 0.937 | ok           |                      1.000 |
| primary        | classical        |            1 |   90.027 | 0.976 | ok           |                      1.000 |
| primary        | classical        |            2 |  nan     | 0.133 | tau_boundary |                      0.000 |
| primary        | classical        |            3 |   79.480 | 0.968 | ok           |                      1.000 |
| equal_mouse    | classical        |            1 |   91.404 | 0.977 | ok           |                      1.000 |
| equal_mouse    | classical        |            2 |  nan     | 0.154 | tau_boundary |                      0.000 |
| equal_mouse    | classical        |            3 |   77.225 | 0.962 | ok           |                      1.000 |
| pca_cohort     | classical        |            1 |   92.049 | 0.976 | ok           |                      1.000 |
| pca_cohort     | classical        |            2 |  nan     | 0.135 | tau_boundary |                      0.000 |
| pca_cohort     | classical        |            3 |   80.227 | 0.964 | ok           |                      1.000 |

## Interpretation and limitations

The classical estimate directly addresses Q10; PCA is a separate test of collective dynamics. Agreement of their orderings supports a shared pattern but does not validate a cellular or synaptic mechanism. Disagreement can arise from neuron weighting, population size, correlated modes, or uncertainty. With a 500-ms baseline and 50-ms bins, very fast decay and decay substantially longer than the fit horizon are weakly resolved. Large offsets, boundaries, low R2, oscillatory/nonmonotonic ACFs, and bootstrap failures should be read alongside any ranking. One exponential is a model summary, not proof that all neurons or components share one timescale.

Prestimulus activity can depend on anticipation, behavior, arousal and trial history; bin-specific mean removal does not remove condition-dependent covariance or all drift. Baseline selection excludes short foreperiods, and 1-s sensitivity selects a different trial set. Low-rate exclusion, sparse area samples, spike-sorting quality and state effects limit generalization. Random train/test splitting can retain slow across-trial dependencies. No new anatomical label, intrinsic membrane constant, or causal hierarchy is inferred.

## Reproduction and files

Open `Q10.ipynb`, or run `python q10_analysis.py --data PATH --out q10_results`. The notebook can display supplied results without raw data, or recompute them. Raw data and existing Q1-Q9 outputs are never modified. `q10_analysis.py` contains the full implementation; `build_q10_notebook.py` builds and executes the notebook. Dependencies: NumPy, pandas, SciPy, matplotlib, threadpoolctl, tabulate, nbformat, nbclient and a Python Jupyter kernel. `provenance.json` records configuration, versions and source hashes; `input_manifest.csv` hashes all raw spike, cluster, area and trial inputs. `unit_acf.csv`, `recording_acf.csv`, `pooled_acf.csv`, `recording_fits.csv`, `pc_fits.csv`, QC tables, paired contrasts and ordering tables permit independent inspection.

Reference: Murray JD et al. (2014), *A hierarchy of intrinsic timescales across primate cortex*, Nature Neuroscience 17, 1661-1663. [DOI](https://doi.org/10.1038/nn.3862); [author-hosted full text and methods](https://www.cns.nyu.edu/wanglab/publications/pdf/murray.nn2014.pdf). Dataset conventions were checked against the locally supplied `data_structure.pdf` (pp. 1-3); the original Q10 wording is in `questionnaire.pdf` (p. 10).
