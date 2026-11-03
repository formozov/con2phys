# Q9 — Which area has the strongest relative excitation?

## Answer

Area **2** has the highest geometric-mean **putative population activity ratio** under the inherited Q7 two-component labels. Area **1** has the lowest mean **30–100 Hz aperiodic exponent**, the candidate for strongest relative excitation under the Gao/Chini interpretation. These are proxy rankings, not a validated measurement of synaptic E/I or proof of a unique biological winner. Brain areas retain the dataset's numeric labels; anatomical identities are not assumed.

The activity comparison of areas 1 and 2 gives Holm-adjusted p=0.3141; the point-estimate leader is therefore not established as higher than both alternatives. Primary activity analysis excludes mice 3, 4, 10, 13 because area 2 has no candidate I units. This missingness is related to the denominator and can bias a complete-case estimate; missing ratios are neither zero nor proof of infinite biological excitation.

Normalizing activity per recorded cell changes the point-estimate leader to **area 3** (area 1: 0.957; area 2: 0.817; area 3: 1.164); none of its pairwise contrasts is significant after Holm correction. Thus the population activity ranking depends substantially on the recorded class counts. Neither definition yields a confident activity-based biological winner.

Mean primary spectral exponents are 2.106, 3.223 and 3.368 for areas 1, 2 and 3, respectively. Area 1 is lower than both alternatives (Holm-adjusted p=0.000023 for each comparison). **Area 1 is therefore the most consistently supported indirect spectral candidate**, while the unvalidated activity classes do not provide convergent confirmation. The highest broadband power is in area 3, which does not mean it has the highest E/I.

Spectral sensitivity leaders: LFP_2-100: area 1 (n=18); LFP_30-100_activity_cohort: area 1 (n=14); LFP_30-45: area 1 (n=18). See the paired contrasts before interpreting these rankings. Primary spectral fits: 54/54 converged; 0 exponent boundary fits; median R²=0.993.

## Primary estimates

Pointwise 95% mouse bootstrap confidence intervals (20,000 replicates, seed 9):

| method          | metric           |   brain_area |   n_mice |    estimate |      ci_low |      ci_high | scale          |
|:----------------|:-----------------|-------------:|---------:|------------:|------------:|-------------:|:---------------|
| GMM_unvalidated | population_ratio |            1 |       14 | 3.09689     | 1.74297     |  5.25861     | geometric mean |
| GMM_unvalidated | population_ratio |            2 |       14 | 4.87243     | 2.49729     | 10.4029      | geometric mean |
| GMM_unvalidated | population_ratio |            3 |       14 | 0.802208    | 0.471261    |  1.48051     | geometric mean |
| LFP_30-100      | exponent         |            1 |       18 | 2.10574     | 2.03515     |  2.17647     | mean           |
| LFP_30-100      | exponent         |            2 |       18 | 3.22267     | 3.06948     |  3.34983     | mean           |
| LFP_30-100      | exponent         |            3 |       18 | 3.36767     | 3.23024     |  3.48733     | mean           |
| LFP_power       | power_1_100      |            1 |       18 | 1.23362e-09 | 9.31399e-10 |  1.73578e-09 | geometric mean |
| LFP_power       | power_1_100      |            2 |       18 | 9.92706e-09 | 7.9861e-09  |  1.20907e-08 | geometric mean |
| LFP_power       | power_1_100      |            3 |       18 | 4.90729e-08 | 4.35125e-08 |  5.53752e-08 | geometric mean |

## Method 1: excitatory/inhibitory activity

Use the existing Q7 six-feature unit table, with its fixed classifier and eligible-unit QC. Candidate narrow-waveform component = putative I; the other component = putative E. For each mouse and area, population ratio = sum of E firing rates / sum of I firing rates. This measures activity, not the E:I unit-count ratio. The secondary per-cell ratio = mean E firing rate / mean I firing rate removes the recorded unit-count factor. In fact population ratio = (N_E/N_I) × per-cell ratio. Common within-mouse duration cancels in both ratios, so the approximate Q7 spike-span duration does not bias these within-mouse ratios. No pseudocount is added: absent classes and zero denominators are missing and excluded as complete paired mice per analysis.

The Q7 report explicitly warns that its two components primarily distinguish burst/ACG phenotypes, with weak waveform separation and no higher mean firing rate in the candidate I class. The labels therefore do **not** establish cell type; the complement of a candidate FS class is not necessarily excitatory. All activity conclusions remain conditional. Sensitivities use TTP <0.3, <0.4, and <0.5 ms on waveform-valid units, and confident GMM classes (I probability ≥0.8, E probability ≤0.2). These thresholds are exploratory, not calibrated across regions. Sampling yields, unobserved neurons, and classification uncertainty limit inference.

## Method 2: LFP spectra

LFP sampling is 500 Hz, following Q2 and the existing connectivity analysis. Each finite, nonconstant channel with ≥16 s is analyzed using Welch PSD (4 s Hann windows, 50% overlap, constant detrending, density scaling). Median channel PSD within each mouse/area avoids voltage cancellation and gives each mouse equal weight. Channel exclusions and durations are exported; no behavioral-state or artifact annotations are available, and these basic checks do not remove every transient artifact.

Fit log10 PSD = offset − χ log10(f) + nonnegative Gaussian peaks. This is a transparent SciPy fixed-background fit, **not** the original Gao model or the FOOOF implementation used by Chini. Up to six residual peaks are added (height ≥0.10, prominence ≥0.08 log10 units), jointly optimized; Gaussian sigma 0.5–8 Hz, exponent constrained to 0–6. Omit ±2 Hz around 50 and 100 Hz. Primary range 30–100 Hz; 2–100 Hz and Gao-inspired 30–45 Hz are sensitivity ranges (45 Hz avoids the mains skirt). The narrow-band fit is especially sensitive to noise/peaks. No knee is fitted; curvature can change the estimated exponent. Fit R², RMSE, convergence, bound flags and all parameters are exported. R²≥0.9/converged/interior-only paired analyses are additional sensitivities, not evidence of biological validity.

Convention: PSD ∝ 1/f^χ, so the signed log–log slope is −χ. **Smaller χ (flatter spectrum) is the hypothesized stronger relative excitation**; larger χ suggests relatively stronger inhibition. No conversion from χ to a numerical synaptic E/I ratio is justified here. Broadband 1–100 Hz power is the sum of retained PSD bins × frequency spacing, omitting mains bins; it is reported in input units² and cannot independently rank E/I. Reference, impedance, depth, cellular geometry, state, oscillations, and noise can affect power and exponent. Cross-area comparisons need particular caution because the proxy relationship need not generalize across network types.

The example-fit figure shows visible curvature across 30–100 Hz. Gaussian terms can absorb broad curvature as well as oscillatory peaks, and upper-band attenuation could reflect preprocessing filters. The filtering history is not independently verified here. Consequently high R² does not prove the aperiodic decomposition is unique or physiological. The 30–45 Hz sensitivity avoids much of the upper-band roll-off and retains area 1 as the lowest-exponent area; the absolute fitted exponents are strongly range-dependent.

## Paired inference and sensitivity

Mice are the independent units; channels and neurons are not independent replicates. Ratios/power use geometric means and log-ratio paired contrasts; exponents use arithmetic means and differences. Each analysis uses only mice complete in all three areas, and reports its own n. Exact two-sided sign-flip tests of paired mean differences assume null sign symmetry. Holm correction covers three area contrasts **within each metric/method**, not all exploratory sensitivities. Bootstrap intervals hold classification and spectral models fixed and omit model uncertainty. A rank alone does not establish separation from both other areas.

The LFP_30-100_activity_cohort sensitivity restricts LFP comparisons to the same 14 complete mice used for primary activity ratios. Other classifier thresholds have different complete-case cohorts, so apparent sensitivity includes both classification and cohort changes.

| method          | metric           | contrast   |   n_mice |   difference |    ci_low |    ci_high |           p | scale      |      p_holm |
|:----------------|:-----------------|:-----------|---------:|-------------:|----------:|-----------:|------------:|:-----------|------------:|
| GMM_unvalidated | population_ratio | 1 minus 2  |       14 |    -0.453192 | -1.31698  |  0.294787  | 0.314087    | log ratio  | 0.314087    |
| GMM_unvalidated | population_ratio | 1 minus 3  |       14 |     1.35079  |  0.756132 |  1.92294   | 0.00134277  | log ratio  | 0.00292969  |
| GMM_unvalidated | population_ratio | 2 minus 3  |       14 |     1.80398  |  0.996229 |  2.66948   | 0.000976562 | log ratio  | 0.00292969  |
| GMM_unvalidated | per_cell_ratio   | 1 minus 2  |       14 |     0.158244 | -0.413655 |  0.716996  | 0.5979      | log ratio  | 0.842041    |
| GMM_unvalidated | per_cell_ratio   | 1 minus 3  |       14 |    -0.195781 | -0.657497 |  0.216967  | 0.421021    | log ratio  | 0.842041    |
| GMM_unvalidated | per_cell_ratio   | 2 minus 3  |       14 |    -0.354025 | -0.890587 |  0.164327  | 0.233032    | log ratio  | 0.699097    |
| LFP_30-100      | exponent         | 1 minus 2  |       18 |    -1.11693  | -1.22694  | -0.996644  | 7.62939e-06 | difference | 2.28882e-05 |
| LFP_30-100      | exponent         | 1 minus 3  |       18 |    -1.26193  | -1.36502  | -1.15331   | 7.62939e-06 | difference | 2.28882e-05 |
| LFP_30-100      | exponent         | 2 minus 3  |       18 |    -0.144999 | -0.270885 | -0.0451558 | 0.0106812   | difference | 0.0106812   |
| LFP_power       | power_1_100      | 1 minus 2  |       18 |    -2.08531  | -2.34424  | -1.78179   | 7.62939e-06 | log ratio  | 2.28882e-05 |
| LFP_power       | power_1_100      | 1 minus 3  |       18 |    -3.68336  | -3.997    | -3.28698   | 7.62939e-06 | log ratio  | 2.28882e-05 |
| LFP_power       | power_1_100      | 2 minus 3  |       18 |    -1.59804  | -1.78674  | -1.42317   | 7.62939e-06 | log ratio  | 2.28882e-05 |

All sensitivity estimates:

| method                     | metric           |   brain_area |   n_mice |    estimate |      ci_low |      ci_high | scale          |
|:---------------------------|:-----------------|-------------:|---------:|------------:|------------:|-------------:|:---------------|
| GMM_confident              | population_ratio |            1 |       14 | 3.49976     | 1.82356     |  6.64875     | geometric mean |
| GMM_confident              | population_ratio |            2 |       14 | 5.97224     | 2.88455     | 13.2746      | geometric mean |
| GMM_confident              | population_ratio |            3 |       14 | 0.842064    | 0.497105    |  1.55084     | geometric mean |
| GMM_confident              | per_cell_ratio   |            1 |       14 | 1.01337     | 0.78091     |  1.29145     | geometric mean |
| GMM_confident              | per_cell_ratio   |            2 |       14 | 0.824473    | 0.501116    |  1.37809     | geometric mean |
| GMM_confident              | per_cell_ratio   |            3 |       14 | 1.22149     | 0.841633    |  1.85125     | geometric mean |
| GMM_unvalidated            | population_ratio |            1 |       14 | 3.09689     | 1.74297     |  5.25861     | geometric mean |
| GMM_unvalidated            | population_ratio |            2 |       14 | 4.87243     | 2.49729     | 10.4029      | geometric mean |
| GMM_unvalidated            | population_ratio |            3 |       14 | 0.802208    | 0.471261    |  1.48051     | geometric mean |
| GMM_unvalidated            | per_cell_ratio   |            1 |       14 | 0.957439    | 0.749519    |  1.2023      | geometric mean |
| GMM_unvalidated            | per_cell_ratio   |            2 |       14 | 0.81731     | 0.514256    |  1.33842     | geometric mean |
| GMM_unvalidated            | per_cell_ratio   |            3 |       14 | 1.1645      | 0.832196    |  1.68865     | geometric mean |
| width_0.3ms                | population_ratio |            1 |        6 | 6.89118     | 2.86365     | 17.4077      | geometric mean |
| width_0.3ms                | population_ratio |            2 |        6 | 2.96728     | 1.15251     |  7.88919     | geometric mean |
| width_0.3ms                | population_ratio |            3 |        6 | 2.21867     | 1.38125     |  3.83489     | geometric mean |
| width_0.3ms                | per_cell_ratio   |            1 |        6 | 0.832901    | 0.424302    |  1.67758     | geometric mean |
| width_0.3ms                | per_cell_ratio   |            2 |        6 | 0.562119    | 0.349849    |  0.855184    | geometric mean |
| width_0.3ms                | per_cell_ratio   |            3 |        6 | 0.635574    | 0.47711     |  0.919215    | geometric mean |
| width_0.4ms                | population_ratio |            1 |        8 | 5.67183     | 2.69384     | 11.5173      | geometric mean |
| width_0.4ms                | population_ratio |            2 |        8 | 2.1031      | 1.13365     |  3.6969      | geometric mean |
| width_0.4ms                | population_ratio |            3 |        8 | 1.11332     | 0.63955     |  2.11993     | geometric mean |
| width_0.4ms                | per_cell_ratio   |            1 |        8 | 1.07413     | 0.636471    |  1.59753     | geometric mean |
| width_0.4ms                | per_cell_ratio   |            2 |        8 | 0.646824    | 0.415997    |  0.958597    | geometric mean |
| width_0.4ms                | per_cell_ratio   |            3 |        8 | 0.511475    | 0.352521    |  0.740258    | geometric mean |
| width_0.5ms                | population_ratio |            1 |       18 | 1.66303     | 1.03655     |  2.58821     | geometric mean |
| width_0.5ms                | population_ratio |            2 |       18 | 1.87101     | 1.09363     |  3.14198     | geometric mean |
| width_0.5ms                | population_ratio |            3 |       18 | 0.507286    | 0.349648    |  0.698307    | geometric mean |
| width_0.5ms                | per_cell_ratio   |            1 |       18 | 1.04488     | 0.889922    |  1.20696     | geometric mean |
| width_0.5ms                | per_cell_ratio   |            2 |       18 | 0.711689    | 0.534232    |  0.951962    | geometric mean |
| width_0.5ms                | per_cell_ratio   |            3 |       18 | 0.516154    | 0.431868    |  0.619603    | geometric mean |
| LFP_2-100                  | exponent         |            1 |       18 | 1.39824     | 1.34559     |  1.45593     | mean           |
| LFP_2-100                  | exponent         |            2 |       18 | 1.7101      | 1.6026      |  1.80147     | mean           |
| LFP_2-100                  | exponent         |            3 |       18 | 1.47091     | 1.33789     |  1.58975     | mean           |
| LFP_2-100_R2_0.9           | exponent         |            1 |       18 | 1.39824     | 1.34559     |  1.45593     | mean           |
| LFP_2-100_R2_0.9           | exponent         |            2 |       18 | 1.7101      | 1.6026      |  1.80147     | mean           |
| LFP_2-100_R2_0.9           | exponent         |            3 |       18 | 1.47091     | 1.33789     |  1.58975     | mean           |
| LFP_30-100                 | exponent         |            1 |       18 | 2.10574     | 2.03515     |  2.17647     | mean           |
| LFP_30-100                 | exponent         |            2 |       18 | 3.22267     | 3.06948     |  3.34983     | mean           |
| LFP_30-100                 | exponent         |            3 |       18 | 3.36767     | 3.23024     |  3.48733     | mean           |
| LFP_30-100_R2_0.9          | exponent         |            1 |       18 | 2.10574     | 2.03515     |  2.17647     | mean           |
| LFP_30-100_R2_0.9          | exponent         |            2 |       18 | 3.22267     | 3.06948     |  3.34983     | mean           |
| LFP_30-100_R2_0.9          | exponent         |            3 |       18 | 3.36767     | 3.23024     |  3.48733     | mean           |
| LFP_30-45                  | exponent         |            1 |       18 | 0.969207    | 0.852128    |  1.09265     | mean           |
| LFP_30-45                  | exponent         |            2 |       18 | 1.77198     | 1.6213      |  1.93177     | mean           |
| LFP_30-45                  | exponent         |            3 |       18 | 1.2903      | 1.19835     |  1.38494     | mean           |
| LFP_30-45_R2_0.9           | exponent         |            1 |       14 | 1.04855     | 0.932579    |  1.1743      | mean           |
| LFP_30-45_R2_0.9           | exponent         |            2 |       14 | 1.81224     | 1.65237     |  1.98966     | mean           |
| LFP_30-45_R2_0.9           | exponent         |            3 |       14 | 1.30398     | 1.19164     |  1.41586     | mean           |
| LFP_30-100_activity_cohort | exponent         |            1 |       14 | 2.08112     | 1.99765     |  2.16625     | mean           |
| LFP_30-100_activity_cohort | exponent         |            2 |       14 | 3.1732      | 2.98783     |  3.32464     | mean           |
| LFP_30-100_activity_cohort | exponent         |            3 |       14 | 3.31154     | 3.15157     |  3.45189     | mean           |
| LFP_power                  | power_1_100      |            1 |       18 | 1.23362e-09 | 9.31399e-10 |  1.73578e-09 | geometric mean |
| LFP_power                  | power_1_100      |            2 |       18 | 9.92706e-09 | 7.9861e-09  |  1.20907e-08 | geometric mean |
| LFP_power                  | power_1_100      |            3 |       18 | 4.90729e-08 | 4.35125e-08 |  5.53752e-08 | geometric mean |

## Interpretation

The two primary methods give different candidate areas. Resolve the question using both the paired contrasts and sensitivity tables; do not treat either point-estimate winner as ground truth. A defensible statement is that area 2 leads the inherited-label activity proxy, while area 1 leads the primary spectral proxy. Validated cell identities, calibrated synaptic recordings or perturbations, matched recording depth/state and reference, and stable rankings across fit ranges would be needed for a stronger biological claim.

## References

- Gao, Peterson & Voytek (2017), [Inferring synaptic excitation/inhibition balance from field potentials](https://pubmed.ncbi.nlm.nih.gov/28676297/). Model and empirical evidence relate spectral slope to relative synaptic contributions, rather than providing a universal calibration.
- Chini et al. (2022), [An increase of inhibition drives the developmental decorrelation of neural activity](https://elifesciences.org/articles/78811). Developmental prefrontal work motivates increasing exponent with increasing relative inhibition; its developmental setting is not a validation across the present areas.
- Donoghue et al. (2020), [Parameterizing neural power spectra into periodic and aperiodic components](https://doi.org/10.1038/s41593-020-00744-x). Basis for distinguishing background from oscillatory peaks.

## Reproduction and files

Run Q9.ipynb from the repository root, or `python q9_analysis.py`. Requires NumPy, pandas, SciPy, matplotlib, tabulate and threadpoolctl; notebook execution additionally needs nbformat/nbclient/ipykernel. Raw data remain external at the configurable DATA path in q9_analysis.py. Existing Q7 files are read-only inputs. Outputs: activity_per_mouse.csv, lfp_per_mouse.csv, spectra.csv, channel_qc.csv, area_summary.csv, paired_comparisons.csv, comparison.png, spectra.png and provenance.json in q9_results. No spike–LFP time alignment is assumed: each modality uses its own full recording; timing mismatches preclude matched-epoch interpretation.

Validation: a synthetic 1/f^1.7 spectrum with an added 60-Hz Gaussian peak recovered exponent 1.7 to within 0.03; the activity ratio/count decomposition and exact sign-flip enumeration on a known three-mouse example were checked. Q9.ipynb was executed against the computed outputs. These numerical checks do not validate the biological proxy assumptions.
