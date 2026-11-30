# con2phys

[Q9_30_50Hz_notebook.ipynb](Q9_30_50Hz_notebook.ipynb) fits each individual LFP
channel with a straight line in log-log power/frequency over **30-50 Hz inclusive**.
The signed coefficient `beta` is the robust Tukey-bisquare slope; ordinary
least-squares slopes are saved alongside it. Run all cells to save per-channel
fit images, coefficients, full spectra and bin-level weights to
`q9_30_50hz_results/animal_<id>/brain_area_<id>/channel_<zero-based index>/`.
Distribution figures compare regions within each animal, pooled channels and
animal-level medians. No line-frequency bins are removed. The notebook embeds
all analysis functions; `q9_30_50hz.py` runs the same workflow from the command
line (`python q9_30_50hz.py --workers 6` for parallel export). Build with
`python build_q9_30_50hz_notebook.py --execute`; numerical and
export checks: `python -m unittest test_q9_30_50hz.py`. Original Q9 is unchanged.

The notebook also averages channel beta within each animal/region, then reports
equal-weight means across paired complete animals with pointwise 95% animal
bootstrap confidence intervals. Three paired null-centered bootstrap-t tests
receive Holm-adjusted p values. Recompute statistics from saved channel fits
without refitting LFP using `python q9_30_50hz.py --statistics-only` (100,000
resamples, seed 9). Results: `beta_mean_bootstrap_summary.csv`,
`beta_mean_bootstrap_comparisons.csv`, `beta_mean_bootstrap.png`, and supporting
animal-level tables, bootstrap samples and configuration in `q9_30_50hz_results/`.

The independent animal-15 quadratic criterion is implemented in
`q3_quadratic_criterion.py` and `save_q3_quadratic_criterium.py`. It uses
`Q(t) = sum_channels (raw_channel(t) - group_mean(t))^2`, then filters the entire
Q curve at 100-225 Hz with a second-order Butterworth filter applied forward
and backward. The signed filtered curve is not rectified. It uses positive crossings
at `filtered_Q >= 1e-8`, and at least four positive filtered-Q maxima of height `>=1e-8` in the
following 50 ms (`[onset, onset+50ms)`, 25 samples at 500 Hz). Only complete
windows qualify. Overlapping qualifying windows are grouped with the earliest
qualifying crossing as onset; no legacy SD gate or 15-ms merge is applied.
All results go to `q3_results/animal_15_all_swr_10sd_quadratic_diff_criterium/`;
the `10sd` in this requested folder name is not a criterion of the new detector.
Run `python save_q3_quadratic_criterium.py --detect-only` to save all candidates,
crossing audits, group/area counts and a full-recording overview. Then run
`python save_q3_quadratic_criterium.py --plot-only --max-per-group 100 --workers 8`
to export up to 100 evenly distributed candidates per area/group, or omit
`--max-per-group` for all candidate images. Five-panel figures retain Q limits
`[0, 1e-7]` and align time zero to the filtered-Q threshold onset, with qualifying
peaks marked. Raw Q is shown in gray and filtered Q in purple; negative filtered
values are clipped by the requested positive display limits. Raw-Q interval
metrics and signed filtered-Q interval metrics are saved separately. The previous
unfiltered results are preserved in the sibling folder ending `_criterium_unfiltered`.
The original detector, notebook and original results are read-only; a saved
fingerprint checks they remain unchanged. Scientific checks:
`python -m unittest test_q3_quadratic_criterion.py`.
The separate notebook `Q3_quadratic_criterium.ipynb` documents and reproduces
this alternative workflow without editing `Q3.ipynb`.
Run `python plot_q3_quadratic_timeline.py --chunk-minutes 5` for five-minute
overview PNG/SVG/PDF plots in the alternative-results folder's `timelines_5min/`.
They show trial phases, filtered quadratic curves with the absolute threshold,
and candidate intervals/onsets for all nine area/group combinations. Each curve
uses the fixed `[0, 1e-7]` scale and peak-preserving 20-ms display ranges;
detection still uses the full 500-Hz curve and all candidate rows.

Run the same quadratic analysis for all 18 animals with
`python run_q3_quadratic_all_animals.py --animal-workers 2 --plot-workers 4`.
Each animal gets `q3_results/animal_<id>_all_swr_10sd_quadratic_diff_criterium/`,
containing all candidate/crossing tables, an overview, up to 100 evenly spaced
five-panel examples per channel group, and five-minute PNG/SVG/PDF timelines.
The batch reuses completed matching animal-15 outputs and validates coverage.
Combined animal, group and region summaries and a completion manifest are saved
under `q3_results/all_animals_quadratic_diff_criterium/`. Review the results in
[Q3_all_animals_quadratic_criterium.ipynb](Q3_all_animals_quadratic_criterium.ipynb).
Rates count candidates
per channel group without deduplication or artifact rejection. Both single-animal
scripts accept `--recording <id>`. Trial rows with missing, unordered or out-of-bounds
markers are omitted from displays and recorded in `trial_timing_audit.csv`;
detection always covers the complete LFP, including those intervals.
Checks: `python -m unittest test_q3_quadratic_criterion.py test_q3_quadratic_animals.py`.

Q3 lists ripple-band SWR candidates across full recordings and all consecutive
10-channel averages. In [Q3.ipynb](Q3.ipynb), set `SWR_UPPER_SD` in the SWR
configuration cell, then rerun the scan cell. The selected setting is a 10 x envelope-SD
peak threshold with 2 x SD boundaries, without mean subtraction. Counts before
and after merging gaps under 15 ms, including zero-count groups, and comparisons
at 3/4/5/6/10 x SD are saved under `q3_results/`. The optional final recount cell
can raise the threshold on saved unmerged candidates without refiltering raw LFPs.
Full candidate and merged-event
CSVs contain timestamps and peaks. Counts are per channel group, without
cross-channel deduplication or confirmation of physiological SWRs.
Checks: `python -m unittest test_q3_swr.py`.

Save representative 10 x SD candidates as three-panel PNGs with unfiltered LFP,
low-pass <55 Hz LFP, and the 100-225 Hz ripple-band LFP:
`python save_q3_swr_examples.py --threshold 10`. The default saves one example
near the median peak strength per recording/area under `q3_results/swr_examples_10sd/`.
The raw panel includes the source channels and their unfiltered group average;
an index CSV records each image's event, channels and source file.
To export every merged detection for animal 15 across all three regions, run
`python save_q3_swr_examples.py --recording 15 --all --by-area --threshold 10 --out q3_results/animal_15_all_swr_10sd`.
Images are organized into `brain_area_1/`, `brain_area_2/` and `brain_area_3/`;
the root index covers every detection and channel group.
For parallel export of the same complete animal image set, use
`python save_q3_animal_swr.py --recording 15 --threshold 10 --workers 8`.
Add `--quadratic-diff` to save a separate four-panel set under
`q3_results/animal_15_all_swr_10sd_quadratic_diff/`. Its fourth panel plots
`Q(t) = sum_channels (raw_channel(t) - group_mean(t))^2`, with the sum and
mean over the highlighted candidate interval. The index CSV also contains
the candidate sum, mean, maximum, channel count and sample count. The metric
uses unfiltered source channels, with no channel-count normalization or time-step factor.
The quadratic-difference panel uses the fixed y-axis limits `[0, 1e-7]`.
Add `--trial-timeline` to this command to include a fifth panel with horizontal
bars for trial, pre-stimulus, stimulus-to-outcome, outcome-to-trial-end and candidate
intervals. Triangles mark recorded stimulus/outcome timestamps; those phase bars
do not represent measured stimulation or outcome-delivery durations. All panels
share the same time axis. The complete five-panel export command is
`python save_q3_animal_swr.py --recording 15 --threshold 10 --workers 8 --quadratic-diff --trial-timeline`.
For a whole-recording overview with trial phases, trial-end timestamps and one
candidate row per area/group, run `python plot_q3_animal_timeline.py --recording 15`.
By default it saves 10-minute chunked PNG/SVG/PDF timelines (for example
`animal_15_timeline_0m_to_10m`) alongside the animal images, plus row counts and
plotting settings. Add `--save-full` to also save a full-recording plot as
`animal_15_full_recording_timeline`, or set `--chunk-minutes 0` to save only the
full timeline. Candidate peak ticks keep brief detections visible; vector files
allow zooming.

The self-contained [final/Q10.ipynb](final/Q10.ipynb) recomputes classical
pre-stimulus intrinsic timescales using 25 ms bins and lags 25, 50, ..., 400 ms.
It includes paired recording-bootstrap intervals, whole-curve paired permutation
tests with Holm correction, fit diagnostics, and classical sensitivity analyses.
Run all cells to save a fresh result folder under `final/q10_classical_results/`.
Rebuild with `python build_q10_classical_notebook.py --execute`; scientific checks:
`python -m unittest test_q10_classical.py`.

Q4 compares within-area mean spike time tiling coefficients at a +/-100 ms
half-window. Open [Q4.ipynb](Q4.ipynb) for paired animal-level BCa bootstrap
intervals, null-centered bootstrap-t tests and Holm correction across the three
area contrasts. Each animal receives equal weight; neuron pairs are not
independent replicates. Statistical tables, cohort details, a figure and provenance
are saved to `q4_results/`. All statistical functions are in the notebook; run
`python -m unittest test_q4_statistics.py` for scientific checks. Requires
NumPy, pandas, SciPy, statsmodels, Matplotlib and seaborn.

Q6 extends directed functional connectivity to all animals and all complete
60-second epochs. Open [Q6.ipynb](Q6.ipynb), also available through
[directional_connectivity.ipynb](directional_connectivity.ipynb). It includes
LFP, pooled-spike and mixed conditional Granger models, diagnostic coverage,
duplicate-input controls and paired mouse-level comparisons. Results and resumable
checkpoints go to `q6_results/`; read [the report](q6_results/report.md) before
interpreting a directional ranking. Run `python -m unittest test_q6_analysis.py`
for scientific checks. Requires statsmodels and threadpoolctl in addition to the
NumPy/pandas/SciPy/Matplotlib stack.

For exploratory Q6 spikes-to-LFP comparisons of 1->2, 3->2 and 3->1, run
`python q6_bootstrap.py`. This uses saved mouse medians, 100,000 null-centered
paired bootstrap-t resamples and Holm correction across the three contrasts.
The [bootstrap report](q6_results/bootstrap_spikes_lfp_report.md) includes
diagnostic-warning fits and does not validate the VAR models. Scientific checks:
`python -m unittest test_q6_bootstrap.py`.

Q8 compares within-area 4–10 Hz spike–LFP phase locking in
[Q8_phase_locking.ipynb](Q8_phase_locking.ipynb). PPC is dimensionless.
The notebook reports paired two-sided mean sign-flip tests with Holm-adjusted
p-values across the three area comparisons, alongside pointwise bootstrap
intervals. Complete recordings receive equal weight. The primary threshold is
50 spikes per neuron; 100/200-spike sensitivity tests form separate exploratory
families. Outputs go to timestamped folders in `phase_locking_results/`.
Requires statsmodels in addition to NumPy/pandas/SciPy/Matplotlib.
Run `python -m unittest test_q8_statistics.py` for scientific checks.

Q15 compares **LFP temporal complexity during `[stim_start, trial_end)`**.
Open [Q15.ipynb](Q15.ipynb) and run all cells; all implementation and scientific
checks are included in the notebook. It computes multiscale sample entropy,
LZ78, equal-duration and surrogate controls, and paired mouse-level comparisons.
Settings, channel sampling, exact duplicate-input exclusions, and interpretation
limits are documented in the notebook. Outputs and resumable per-mouse checkpoints
go to `q15_results/`; the computed answer is in [its report](q15_results/report.md).
The notebook requires NumPy, pandas, SciPy, Numba, Matplotlib and IPython.

Q13 compares neural dimensionality across the three recorded brain areas during
`[stim_start, outcome)`. Start with [Q13.ipynb](Q13.ipynb) for the executed analysis
and [the report](q13_results/report.md) for methods, estimates and limitations.

Reproduce from the local dataset:

```powershell
python q13_analysis.py --data C:\Users\Admin\Documents\Barcelona_Hackathon\dataset
python build_q13_site.py
python build_q13_notebook.py
```

Open `q13_site/dist/index.html` for the offline interactive plot explorer.
Generated tables, figures and webpage assets are excluded from Git; the notebook,
analysis code, webpage template, builders and report are retained.

Q14 compares **within-area modularity over the entire recording** using STTC
half-windows of 5/10/20/50/100 ms. Open [Q14.ipynb](Q14.ipynb) for the executable
implementation, estimates, paired mouse-level tests, neuron-count/density
controls, and the intertrial-only sensitivity. Raw inputs, Q4 and Q13 are unchanged.
Tables, STTC matrices, figures and provenance are written to `q14_results/`.
Q14 additionally requires NetworkX. Run `python -m unittest test_q14_analysis.py`
for scientific checks, or `python build_q14_notebook.py --execute` to regenerate
and execute the notebook using the current Python environment.

The larger-population extension in `q13_population.py` adds matching to each
mouse's minimum area count, PR(N) curves through all recorded neurons, and
all-neuron covariance-moment estimates at reference sizes 5/10/20/30. Model
extrapolations and disjoint-neuron validation errors are explicitly reported.
All four bin widths are retained. The five-neuron analysis remains the original
primary comparison; the extensions are exploratory.

Scientific checks: `python -m unittest test_q13_analysis.py`. Optional browser
checks: `python test_q13_site.py` (local Chrome and `websocket-client` required).
The analysis requires NumPy, pandas, SciPy, Matplotlib and threadpoolctl; notebook
and webpage generation also require nbformat, nbclient, jupyter-client, ipykernel
and Plotly. Exact analysis versions and input hashes are saved with the results.
