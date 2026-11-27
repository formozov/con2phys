# Q7: Petersen et al. (2021) classification

Python adaptation of [Petersen et al., Neuron 2021](https://doi.org/10.1016/j.neuron.2021.09.002),
section **Putative cell-type characterization**, Figure 5 and Supplementary Figure 7.

## Rules and implementation

- Narrow interneuron (putative FS candidate): TTP <= 0.450 ms.
- Wide interneuron: TTP > 0.450 ms and fitted ACG tau_rise > 6 ms.
- Others / putative pyramidal: TTP > 0.450 ms and tau_rise <= 6 ms.
- Invalid waveform or required ACG fit failure: unclassified. Narrow classification does not require a fit.

The primary waveform threshold is **0.450 ms from the paper**. A 0.425-ms sensitivity
matches current software defaults. Wide interneurons are not automatically fast-spiking;
the narrow-only fraction answers the putative FS question, while the combined fraction
answers the broader interneuron question. These extracellular labels do not confirm cell identity.

Waveforms are supplied average 128-sample traces at 30 kHz. Cubic-spline upsampling to
120 kHz, baseline subtraction, polarity orientation and trough-to-following-peak duration
are used. With no supplied snippet time-zero metadata, the dominant extremum determines
alignment and the whole following snippet is searched for the rebound. Flat, nonfinite,
edge-trough and missing/edge-rebound traces are unclassified. This is an input adaptation,
not a claim to reproduce CellExplorer's waveform extraction from continuous filtered data.
The elapsed TTP calculation avoids one-based MATLAB indexing offsets.

ACGs contain **all distinct spike pairs**, not just adjacent ISIs. Bins are centered
-50:0.5:50 ms; counts are divided by number of reference spikes and bin width to give
conditional rate in Hz. No smoothing or recording-edge correction is applied. The fit
uses positive centers 0.5:0.5:50 ms and suppresses the 0.5-ms bin, following fit_ACG.m.
The raw exported ACG retains all non-self-pair counts. The model is
`max(c*(exp(-(t-f)/a)-d*exp(-(t-f)/b))+h*exp(-(t-f)/g)+e, 0)`.
Here **b is fitted rise time**, not ACG peak latency. Start and bounds follow the original
implementation; SciPy bounded least squares replaces MATLAB's Curve Fitting Toolbox.
Parameter estimates can be poorly identifiable; convergence alone does not establish a good fit.

## Counts and QC

1449 units from 18 mice. Pooled subtype counts:

| cell_type          |   n_units |
|:-------------------|----------:|
| Narrow interneuron |       402 |
| Wide interneuron   |       396 |
| Putative pyramidal |       581 |
| Unclassified       |        70 |

|   brain_area |   total_units |   valid_waveforms |   polarity_flipped |   successful_acg_fits |   classified |   fit_warnings |   initialization_disagreements |
|-------------:|--------------:|------------------:|-------------------:|----------------------:|-------------:|---------------:|-------------------------------:|
|            1 |       649.000 |           649.000 |             17.000 |               599.000 |      609.000 |        353.000 |                         65.000 |
|            2 |       478.000 |           478.000 |              9.000 |               458.000 |      464.000 |        306.000 |                         31.000 |
|            3 |       322.000 |           322.000 |             17.000 |               303.000 |      306.000 |        140.000 |                         19.000 |

|   brain_area |   Narrow interneuron |   Wide interneuron |   Putative pyramidal |   Unclassified |
|-------------:|---------------------:|-------------------:|---------------------:|---------------:|
|            1 |              143.000 |            135.000 |              331.000 |         40.000 |
|            2 |              122.000 |            205.000 |              137.000 |         14.000 |
|            3 |              137.000 |             56.000 |              113.000 |         16.000 |

115 units change label with a second
initialization. 86 converged fits have R² < 0.5;
641 fits touch a parameter bound. Fit diagnostics and all
parameters are in unit_classification.csv. The original-start rule is primary;
alternative initialization and an R² >= 0.5 requirement for wide-waveform decisions are sensitivities.
No sorting-quality metadata, optotagging or monosynaptic validation are available here.

## Waveform and autocorrelogram summaries

Population plots show the **median and interquartile range across neurons**, with equal
neuron weights. Shading is descriptive dispersion, not a confidence interval. Waveforms
are trough-aligned and normalized to unit trough amplitude; no physical amplitude units
are asserted. Both per-unit peak-normalized ACG shapes and conditional rates in Hz are
shown. The zero bin is omitted in normalized shape plots. Raw ACG rates remain unsmoothed.
Subtypes and each brain area are displayed separately. These contrasts partly reflect
the measurements used to define the classes and are not independent validation.

![Interneurons and others by area](waveform_acg_summary.png)

![Three subtypes](subtype_waveform_acg_summary.png)

![Representative neurons](representative_neurons.png)

Examples are selected by distance to each subtype's median TTP and rise time among
converged fits, rather than by best fit quality. Every unit's waveform, ACG and fitted
curve is saved in waveforms_and_autocorrelograms.npz, indexed by mouse and cluster ID.
class_feature_summary.csv gives feature medians, quartiles and available-unit counts;
rise-time summaries include only converged fits. population_curves.csv
contains the plotted curves. Pooling neurons makes these descriptive summaries sensitive
to the number of units recorded per mouse; area inference below gives mice equal weight.

## Area comparison: narrow interneurons / putative FS candidates

|    |   brain_area |   mean_percent |   CI95_lower_percent |   CI95_upper_percent |   n_mice | denominator     |
|---:|-------------:|---------------:|---------------------:|---------------------:|---------:|:----------------|
|  0 |            1 |         25.941 |               17.131 |               35.977 |       18 | valid waveforms |
|  1 |            2 |         26.901 |               21.743 |               32.231 |       18 | valid waveforms |
|  2 |            3 |         43.438 |               37.165 |               49.987 |       18 | valid waveforms |

|    | contrast            |   difference_pp |   CI95_lower_pp |   CI95_upper_pp |   p_exact |   p_Holm |
|---:|:--------------------|----------------:|----------------:|----------------:|----------:|---------:|
|  0 | Area 2 minus area 1 |           0.960 |          -9.250 |           9.955 |     0.852 |    0.852 |
|  1 | Area 3 minus area 1 |          17.497 |           8.190 |          26.718 |     0.002 |    0.004 |
|  2 | Area 3 minus area 2 |          16.537 |           8.428 |          24.508 |     0.001 |    0.004 |

## Area comparison: all putative interneurons (narrow + wide)

|    |   brain_area |   mean_percent |   CI95_lower_percent |   CI95_upper_percent |   n_mice | denominator        |
|---:|-------------:|---------------:|---------------------:|---------------------:|---------:|:-------------------|
|  0 |            1 |         47.526 |               38.132 |               57.483 |       18 | classifiable units |
|  1 |            2 |         71.446 |               66.014 |               76.591 |       18 | classifiable units |
|  2 |            3 |         65.225 |               58.267 |               72.408 |       18 | classifiable units |

|    | contrast            |   difference_pp |   CI95_lower_pp |   CI95_upper_pp |   p_exact |   p_Holm |
|---:|:--------------------|----------------:|----------------:|----------------:|----------:|---------:|
|  0 | Area 2 minus area 1 |          23.919 |          10.662 |          36.433 |     0.003 |    0.010 |
|  1 | Area 3 minus area 1 |          17.699 |           7.414 |          27.791 |     0.005 |    0.010 |
|  2 | Area 3 minus area 2 |          -6.220 |         -15.661 |           3.594 |     0.233 |    0.233 |

Narrow-only fractions use all valid-waveform units as denominator: a broad waveform
is known to be non-narrow even when its ACG fit fails. Combined-interneuron fractions
use classifiable recorded units as denominator within each mouse and area.
Only complete mouse triplets enter area inference. Mice receive equal weight;
20,000 paired mouse bootstrap replicates give pointwise 95% CIs.
Exact paired sign-flip tests assume independent mice and sign-symmetric differences
under the null. Holm correction covers the three area contrasts separately for each
endpoint (narrow and combined); the two endpoint families are not jointly corrected.
Classifier uncertainty is not included. These are recorded-unit fractions, not anatomical density.
Firing rates in descriptive tables use each mouse's observed global spike-time span;
that approximation is not used in the classification rules.

## Sensitivity

|    | method                        |   brain_area |   n_classified |   n_mice |   mean_interneuron_percent |   n_narrow |   n_wide |   n_pyramidal |   n_unclassified |
|---:|:------------------------------|-------------:|---------------:|---------:|---------------------------:|-----------:|---------:|--------------:|-----------------:|
|  0 | paper_0.450ms                 |            1 |            609 |       18 |                     47.526 |        143 |      135 |           331 |               40 |
|  1 | paper_0.450ms                 |            2 |            464 |       18 |                     71.446 |        122 |      205 |           137 |               14 |
|  2 | paper_0.450ms                 |            3 |            306 |       18 |                     65.225 |        137 |       56 |           113 |               16 |
|  3 | software_0.425ms              |            1 |            605 |       18 |                     41.635 |         94 |      149 |           362 |               44 |
|  4 | software_0.425ms              |            2 |            464 |       18 |                     70.765 |        113 |      211 |           140 |               14 |
|  5 | software_0.425ms              |            3 |            306 |       18 |                     61.390 |        124 |       59 |           123 |               16 |
|  6 | alternative_initialization    |            1 |            613 |       18 |                     49.657 |        143 |      146 |           324 |               36 |
|  7 | alternative_initialization    |            2 |            457 |       18 |                     74.475 |        122 |      217 |           118 |               21 |
|  8 | alternative_initialization    |            3 |            296 |       18 |                     67.040 |        137 |       57 |           102 |               26 |
|  9 | wide_requires_R2_at_least_0.5 |            1 |            592 |       18 |                     47.479 |        143 |      127 |           322 |               57 |
| 10 | wide_requires_R2_at_least_0.5 |            2 |            413 |       18 |                     73.692 |        122 |      178 |           113 |               65 |
| 11 | wide_requires_R2_at_least_0.5 |            3 |            302 |       18 |                     64.939 |        137 |       53 |           112 |               20 |

Unclassified counts and denominators can change between sensitivities; compare these
alongside percentages. Thresholds were developed on hippocampal/visual-cortex data;
brain areas here are anonymized, so transfer validity cannot be established.

## Reproduction and sources

Run all cells of Q7_Petersen2021.ipynb, or run q7_petersen2021.py. Per-mouse checkpoints
are reused only when raw-input SHA256 hashes and settings match. The notebook embeds
all implementation code. provenance.json records raw-input hashes, settings, versions
and source URLs. Original Q7 files and earlier result directories are preserved.

- [Petersen et al. (2021), CellExplorer](https://doi.org/10.1016/j.neuron.2021.09.002)
- [ACG equation, original initial point and bounds](https://github.com/petersenpeter/CellExplorer/blob/main/calc_CellMetrics/fit_ACG.m)
- [Waveform metric implementation](https://github.com/petersenpeter/CellExplorer/blob/main/calc_CellMetrics/calc_waveform_metrics.m)
- [Software classification rules (0.425-ms default, unlike paper)](https://github.com/petersenpeter/CellExplorer/blob/main/+celltype_classification/standard.m)
- [ACG fitting documentation](https://cellexplorer.org/pipeline/acg-fit/)

Source code/documentation inspected 2026-11-27. This Python implementation follows the
published rules with the explicit adaptations above; it has not been numerically
cross-validated against MATLAB CellExplorer on these raw inputs.
