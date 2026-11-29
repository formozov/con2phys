"""Build Q6 and the existing directional-connectivity notebook entry point."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parent

BOOTSTRAP_MARKDOWN = '''## Exploratory spikes-to-LFP bootstrap comparisons

Compare **1->2, 3->2 and 3->1** using the saved primary-cohort mouse medians.
This section can run after configuration using the existing `per_mouse.csv`, without
refitting the recordings. It includes diagnostic-warning epochs and compares fitted
GC scores; it does not validate the underlying VAR models or biological directionality.

Two-sided, null-centered paired bootstrap-t tests use **100,000 mouse resamples**.
Holm correction covers the **three requested pairwise comparisons**, as a separate
exploratory family. The 95% percentile bootstrap intervals are pointwise, not
multiplicity-adjusted. Mice remain the independent units; epochs are not resampled as mice.
The original qualified-only analysis and its diagnostic thresholds still apply.

The report, comparison tables, mouse rows and provenance are saved under `q6_results/`
with the prefix `bootstrap_spikes_lfp`. Implementation: `q6_bootstrap.py`;
scientific checks: `python -m unittest test_q6_bootstrap.py`.
'''

BOOTSTRAP_CODE = '''from q6_bootstrap import run as run_spikes_lfp_bootstrap

bootstrap_results = run_spikes_lfp_bootstrap(
    source=OUT / 'per_mouse.csv', out=OUT,
    n_resamples=100_000, seed=6, alpha=0.05,
)
display(Markdown(bootstrap_results['report']))'''


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md('''# Q6. Which area pair has the strongest directed functional connectivity?

Extend the original conditional time-domain Granger analysis to **all 18 animals** and
**all complete 60-second epochs**. Compare three-LFP, three-regional-spike-count, and
joint six-signal models. All six cross-area directions are retained. The questionnaire
specifically offers **1→2, 3→2, and 3→1**; their paired comparison is reported separately.

This is Q6 in the questionnaire. `Q6_phase_locking.ipynb` implements questionnaire Q8
and is unchanged. `directional_connectivity.ipynb` is an equivalent entry point to this
notebook. Keep `q6_analysis.py`, `directional_connectivity.py`, and `test_q6_analysis.py`
alongside it. Raw inputs and the original `directional_example/` are read only.

Conditional Granger connectivity measures predictive directionality, not anatomical or
intervention-based causation. Diagnostic-warning models provide descriptive scores only.'''),
        md('''## Configuration

Default settings preserve the original model: LFP sampling 500 Hz, shared 10-ms bins,
10 lags (100-ms maximum history), and nonoverlapping 60-s epochs over the entire recording.
LFP channels are reduced by their exact median before boxcar bin averaging; no zero-phase
temporal filter is added. Spike counts are pooled within each area. No temporal offsets
are inferred or fitted. LFP-only fits remain available when spike alignment fails.

The first run hashes inputs and fits every recording; unchanged completed mouse checkpoints
are reused on subsequent runs. Change `DATA` if needed. Set `RECOMPUTE=True` to force fresh
fits. All settings, source hashes, input hashes, dependencies, exclusions and cohorts are
exported under `q6_results/`. The complete implementation is displayed at the end.'''),
        code('''from pathlib import Path
from IPython.display import display, Markdown, Code
from q6_analysis import Settings, run_all, write_report, plot_results

ROOT = Path.cwd()
DATA = Path(r'C:\\Users\\Admin\\Documents\\Barcelona_Hackathon\\dataset')
OUT = ROOT / 'q6_results'
RECOMPUTE = False
SETTINGS = Settings(
    fs=500.0, bin_seconds=0.010, lag_bins=10,
    epoch_seconds=60.0, max_epochs=None, workers=3,
    alpha=0.05, min_qualified_epochs=10,
    min_qualified_fraction=0.50, min_mice=8,
    bootstrap_repeats=10000, seed=6,
)
display(SETTINGS)'''),
        md('''## Scientific checks

The optimized Wald/SSE calculation is checked against the original nested OLS regressions
and statsmodels' VAR Granger F tests for both three- and six-signal models. Other checks
cover known-direction recovery, scale invariance, exact channel medians, modality-specific
alignment failures, duplicate-file gating, paired mouse inference, diagnostic thresholds,
and completed-cache reuse. No result is obtained by treating epochs as independent mice.'''),
        code('''import unittest
suite = unittest.defaultTestLoader.loadTestsFromName('test_q6_analysis')
checks = unittest.TextTestRunner(verbosity=1).run(suite)
assert checks.wasSuccessful(), 'Resolve failed scientific checks before interpreting the analysis.' '''),
        md('''## Run every animal and epoch

Whole-recording spike/LFP bounds must agree for spike and mixed models. Incompatible
recordings remain in QC with their reasons. This conservative rule follows the original
example; no spikes are clipped or shifted to force alignment. Bounds agreement alone
does not prove synchronization.

Exact duplicated LFP groups are identified with SHA-256. All members are excluded from
primary LFP-dependent comparisons; a sensitivity retains their lowest-ID representative.
Spike-only models do not depend on LFP amplitudes, so duplicate LFP values alone do not
exclude them. Every discovered recording is attempted and its outcomes exported.'''),
        code('''results = run_all(DATA, OUT, SETTINGS, recompute=RECOMPUTE)
report = write_report(results, OUT, SETTINGS)
display(results['recording_qc'].drop(columns='lfp_identity'))
display(Markdown(report))'''),
        md('''## Directional estimates and questionnaire options

Within each animal, first take the median GC across retained epochs; then give animals
equal weight. The first row includes diagnostic-warning fits and is explicitly descriptive.
The second uses qualified models only. A qualified animal needs at least 10 qualified
epochs and 50% of all attempted epochs for that model. Sparse qualified results are
shown as unavailable, not as zero connectivity.

Bootstrap intervals resample paired mouse rows and are pointwise. Exact paired sign-flip
tests are only reported for qualified summaries with at least eight complete mice. Holm
correction covers three contrasts among questionnaire LFP options; exploratory all-six
families have 15 contrasts per signal scope/cohort. These correction families are separate.
Group comparisons assume independent mice and symmetric paired differences under the null.

Epoch-level BH q values test predictive coefficients in qualified primary-cohort fits;
they do not establish which connection is strongest across animals.'''),
        code('''plot_results(results, OUT)
display(results['direction_summary'].query(
    "cohort == 'primary' and scope == 'LFP->LFP' and family == 'questionnaire_options'"))
display(results['paired_comparisons'].query(
    "cohort == 'primary' and scope == 'LFP->LFP' and family == 'questionnaire_options'"))
display(results['direction_summary'].query("cohort == 'primary' and family == 'all_six'"))'''),
        md(BOOTSTRAP_MARKDOWN),
        code(BOOTSTRAP_CODE),
        md('''## Diagnostic coverage and sensitivity

Qualified models must be stable, reject every input unit root at 0.05, and pass adjusted
residual-whiteness testing at 0.05. Passing these screens does not prove adequacy; failed
fits cannot support valid model-based directionality merely because their GC is large.
The model order and thresholds are retained rather than selected to obtain significance.

Compare retained fractions, independent-mouse cohorts and duplicate-representative
sensitivities below. Common inputs, reference, signal mixing, behavior, unequal unit
counts and unobserved regions remain limitations. Boxcar averaging has limited anti-alias
rejection. Linear population-count GC is not a point-process model of individual neurons.'''),
        code('''display(results['qc'].groupby(['modality','status']).size().rename('n').to_frame())
display(results['qc'].loc[results['qc'].status.eq('excluded')])
epoch_qc = results['qc'].loc[results['qc'].epoch.notna()].copy()
display(epoch_qc.groupby(['num_rec','modality']).agg(
    attempted_epochs=('status','size'),
    qualified_epochs=('status', lambda x: x.eq('ok').sum()),
    median_whiteness_p=('whiteness_p','median')))
display(results['per_mouse'])
display(results['direction_summary'].query(
    "scope == 'LFP->LFP' and family == 'questionnaire_options'"))'''),
        md('''## Implementation and method references

The executable implementation is in the two local files below. Edit them and rerun to
invalidate stale computation checkpoints automatically. The notebook builder is
`build_q6_notebook.py`.

References: [statsmodels VAR Granger F test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_causality.html)
and [residual-whiteness test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_whiteness.html).'''),
        code('''display(Code((ROOT / 'directional_connectivity.py').read_text(encoding='utf-8'), language='python'))
display(Code((ROOT / 'q6_analysis.py').read_text(encoding='utf-8'), language='python'))'''),
    ])
    notebook.metadata['kernelspec'] = dict(display_name='Python 3',language='python',name='python3')
    nb.validate(notebook)
    for name in ('Q6.ipynb','directional_connectivity.ipynb'):
        nb.write(notebook,ROOT/name)
    return notebook


if __name__ == '__main__':
    build()
