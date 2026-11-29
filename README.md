# con2phys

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
