# Q7: six-feature GMM

**Biological interpretation caution:** The component labeled candidate_FS has only modestly shorter waveform means (TTP 0.481 versus 0.528 ms) and no higher mean log firing rate. It has substantially greater burstiness (BI 0.133 versus 0.024) and shorter ACG peak latency (6.47 versus 38.28 ms). Thus the two-component solution primarily separates burst/ACG phenotypes and does not provide a convincing FS-versus-other partition. Tables and legacy field names containing FS refer to this unvalidated candidate component. Its percentages must not be presented as established interneuron fractions. BIC continues to improve through K=6, which also argues against taking K=2 as a complete description.

Feature vector: [T_TP (ms), W_half (ms), log10(FR/Hz), CV2, BI, tau_ACG (ms)]. All six features are standardized together across eligible pooled units, without using brain area labels. Unlike the previous model, T_TP is not log transformed.

BI = fraction of ISIs <6 ms (explicit operational definition; burst indices have multiple conventions). CV2 = mean of 2*abs(ISI_next-ISI)/(ISI_next+ISI). tau_ACG = peak latency of the positive-lag ACG between 2 and 100 ms, in 1 ms bins, smoothed with a Gaussian sigma of 1 ms; centers range 2.5-99.5 ms. Every distinct spike pair within 100 ms contributes; this is not an ISI histogram. This measures ACG peak latency, not an exponential decay constant. At low spike counts or flat ACGs this feature is noisy; no significance-based peak detection is imposed.

Primary GMM: 2 full-covariance components, 20 initializations, seed 42, covariance regularization 1e-5. Two components are retained for comparison to the earlier analysis, not selected by BIC. K=1..6 diagnostics are exported. Components are interpreted by the lower sum of standardized TTP and half-width means, never by which area has more neurons. Other features contribute to clustering and are reported for biological interpretation. The FS name remains putative; clustering alone does not establish inhibitory identity.

## Component means (input units)

|   component |   ttp_ms |   halfwidth_ms |   log10_FR |    cv2 |     BI |   tau_ACG_ms |   mixture_weight | label                    |
|------------:|---------:|---------------:|-----------:|-------:|-------:|-------------:|-----------------:|:-------------------------|
|           0 |   0.5281 |         0.2152 |     0.6806 | 0.8599 | 0.0235 |      38.2763 |           0.6988 | other                    |
|           1 |   0.4811 |         0.1954 |     0.6481 | 1.0671 | 0.1326 |       6.4720 |           0.3012 | candidate_FS_unvalidated |

## Quality control

|   brain_area |   total_units |   valid_waveforms |   eligible |
|-------------:|--------------:|------------------:|-----------:|
|            1 |           649 |               632 |        632 |
|            2 |           478 |               469 |        469 |
|            3 |           322 |               305 |        305 |

## Area estimates

|   brain_area |   mean_percent |   CI95_lower_percent |   CI95_upper_percent |   n_mice |   n_putative_FS |   n_units |   pooled_percent |
|-------------:|---------------:|---------------------:|---------------------:|---------:|----------------:|----------:|-----------------:|
|       1.0000 |        29.2330 |              20.9217 |              38.1903 |  18.0000 |        172.0000 |  632.0000 |          27.2152 |
|       2.0000 |        13.9337 |               7.9855 |              20.5926 |  18.0000 |         63.0000 |  469.0000 |          13.4328 |
|       3.0000 |        56.5598 |              49.4151 |              63.7188 |  18.0000 |        174.0000 |  305.0000 |          57.0492 |

## Paired comparisons

| contrast            |   difference_percentage_points |   CI95_lower_pp |   CI95_upper_pp |   p_exact |   p_Holm |
|:--------------------|-------------------------------:|----------------:|----------------:|----------:|---------:|
| Area 2 minus area 1 |                      -15.29924 |       -26.51751 |        -4.05503 |   0.01790 |  0.01790 |
| Area 3 minus area 1 |                       27.32685 |        16.08982 |        38.05938 |   0.00039 |  0.00078 |
| Area 3 minus area 2 |                       42.62609 |        35.68915 |        49.73917 |   0.00001 |  0.00002 |

Estimates are mean fractions across 18 mice, each weighted equally. This is a fraction among eligible recorded units, not anatomical cells per volume. Primary eligibility requires the earlier morphological waveform QC plus six finite features; no imputation. 20,000 paired mouse bootstrap replicates, seed 42, supply pointwise 95% intervals. Exact two-sided mouse-level sign flips are Holm-corrected over three contrasts. Symmetric mouse-level differences under the null are assumed. Classifier and scaler are held fixed; CIs omit classifier uncertainty. The all-unit denominator sensitivity counts ineligible units as non-FS and is conservative, not a claim that their cell type is known.

## Sensitivity: mean percentages

| method                |      1 |      2 |      3 |
|:----------------------|-------:|-------:|-------:|
| all_units_denominator | 28.433 | 13.744 | 54.678 |
| diagonal_covariance   | 40.091 | 18.559 | 59.958 |
| plus_rate_10Hz        |  7.026 |  3.592 | 10.608 |
| primary               | 29.233 | 13.934 | 56.560 |
| probability_0.8       | 23.891 | 10.471 | 50.778 |

## Model fit diagnostics

|   n_components |       BIC |       AIC | converged   |   n_iterations |
|---------------:|----------:|----------:|:------------|---------------:|
|              1 | 21844.934 | 21703.224 | True        |              2 |
|              2 | 18813.462 | 18524.795 | True        |             26 |
|              3 | 17543.587 | 17107.961 | True        |             32 |
|              4 | 17081.785 | 16499.201 | True        |             24 |
|              5 | 16774.757 | 16045.215 | True        |             23 |
|              6 | 16572.228 | 15695.728 | True        |             66 |

## Initialization stability (same primary model)

|    seed |         BIC |   adjusted_rand_index |   FS_label_agreement |
|--------:|------------:|----------------------:|---------------------:|
| 0.00000 | 18813.46224 |               1.00000 |              1.00000 |
| 1.00000 | 18813.46102 |               1.00000 |              1.00000 |
| 2.00000 | 18813.46224 |               1.00000 |              1.00000 |
| 3.00000 | 18813.46224 |               1.00000 |              1.00000 |
| 4.00000 | 18813.46102 |               1.00000 |              1.00000 |

Waveform extraction follows the earlier script: baseline median first 20 samples, rebound search 1.5 ms, half-width from interpolated half-amplitude crossings. 30 kHz waveform sampling and ID order are confirmed in the dataset documentation. FR uses the global observed spike-time span per mouse as approximate duration. Mouse 2 has negative timestamps; mouse 12's spike span exceeds LFP duration, so LFP timing is not used. No additional spike-sorting quality filters are claimed.

Reproduce with `python q7_results_gmm_6features/analysis.py` from the repository root. The original q7_results and Q7.ipynb are not modified. The extractor and statistical helpers are imported read-only from ../q7_fast_spiking.py; its SHA256 is recorded. A copy of the executed six-feature notebook and fitted model is saved here.

References for context: [waveform and ACG features](https://academic.oup.com/brain/article/140/9/2355/4065263), [different burst-index conventions](https://pmc.ncbi.nlm.nih.gov/articles/PMC6031583/). Feature definitions above are explicit analysis choices, not a claim to reproduce either paper's full classifier.

Highest candidate-component fraction: area 3. The biological FS interpretation is unvalidated. See corrected pairwise p-values before inferring that it exceeds each other area.
