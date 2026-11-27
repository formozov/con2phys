"""Build the standalone Q7 Petersen et al. (2021) notebook from maintained source."""
from pathlib import Path
import nbformat as nb

ROOT = Path(__file__).resolve().parent


def build():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    cells = [md('''# Q7: putative interneurons using Petersen et al. (2021)

This standalone notebook implements the classification in **Petersen PC, Siegle JH,
Steinmetz NA, Mahallati S, Buzsáki G. (2021). CellExplorer: A framework for visualizing
and characterizing single neurons. Neuron 109, 3594–3608.e2.**
[DOI: 10.1016/j.neuron.2021.09.002](https://doi.org/10.1016/j.neuron.2021.09.002).
See *Putative cell-type characterization*, Figure 5 and Supplementary Figure 7.

The method uses **waveform trough-to-peak duration and a fitted ACG rise time**:

| Putative class | Published rule |
|---|---|
| Narrow interneuron / FS candidate | TTP ≤ 0.450 ms |
| Wide interneuron | TTP > 0.450 ms and fitted ACG rise time > 6 ms |
| Others / putative pyramidal | TTP > 0.450 ms and fitted ACG rise time ≤ 6 ms |

Narrow and wide interneurons are combined for the requested interneuron-versus-others
summaries; their subtypes are also shown separately. **Wide interneurons are not
automatically fast-spiking.** Unclassifiable neurons remain a separate category.
The published boundaries were developed on hippocampal/visual-cortex recordings;
these anonymized areas do not supply independent cell-type validation.

Run all cells with an Anaconda Python kernel. Dependencies: numpy, pandas, scipy,
matplotlib, joblib, threadpoolctl, tabulate. All analysis functions are embedded;
the notebook does not import either previous Q7 analysis or its supporting module.
Raw inputs and all earlier Q7 notebooks/results are preserved.'''),
        md('''## 1. Imports and published model settings

The **0.450-ms paper threshold** is primary. A 0.425-ms sensitivity matches the current
CellExplorer default. The clipped triple-exponential equation, initial point and
parameter bounds follow [fit_ACG.m](https://github.com/petersenpeter/CellExplorer/blob/main/calc_CellMetrics/fit_ACG.m),
whose header records an edit date of 21 September 2021.

SciPy replaces MATLAB's fitting toolbox. This is a Python adaptation, not an execution
of the complete CellExplorer pipeline or a claim of numerical identity to MATLAB.''')]
    source = (ROOT/'q7_petersen2021.py').read_text(encoding='utf-8')
    sections = source.split('# %% ')[1:]
    for section in sections:
        title, body = section.split('\n',1)
        if title.startswith('Command-line'):
            continue
        if title != 'Imports and settings':
            cells.append(md('## '+title))
        cells.append(code(body.strip()))
        if title == 'Imports and settings':
            cells.extend([md('''## 2. Configuration

Edit `DATA` if needed. Outputs go into a new dedicated `q7_results_petersen2021` folder.
Each mouse checkpoint is reused when raw-input hashes and settings match; set
`RECOMPUTE = True` to fit everything again. `WORKERS` uses independent fitting processes.

Available waveforms have 128 samples at 30 kHz, without explicit snippet time-zero
metadata. We spline-upsample to 120 kHz, orient the dominant extremum negative and
measure the following rebound. This replaces the time-zero window in CellExplorer's
waveform routine; the elapsed-time definition avoids one-based indexing offsets.
No new filter is applied to supplied mean waveforms. Invalid or missing-rebound
waveforms are excluded and counted in QC.'''),
                code(r"""DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = Path.cwd() / 'q7_results_petersen2021'
WORKERS = 4
RECOMPUTE = False
SETTINGS = Settings(workers=WORKERS)
assert DATA.exists(), f'Dataset not found: {DATA}'
print(f'Inputs: {DATA}')
print(f'Outputs: {OUT.resolve()}')
display(pd.Series(asdict(SETTINGS), name='value').to_frame())""")])
    cells.extend([
        md('''## Calculation checks

Before reading the full dataset, compare exact ACG counts to a brute-force count of
all ordered, non-self pairs; check symmetry and rate normalization; check the
analytic fitting Jacobian by numerical differentiation; and verify boundary rules.
These synthetic checks do not validate biological identity or MATLAB equivalence.'''),
        code('''from scipy.optimize._numdiff import approx_derivative

toy = np.array([0., .0013, .0037, .0099, .0321, .0511, .0802])
counts, rates = autocorrelogram(toy)
diffs = toy[None, :] - toy[:, None]
off_diagonal = ~np.eye(len(toy), dtype=bool)
selected = diffs[off_diagonal]
selected = selected[np.abs(selected) < .05025]
bins = np.sign(selected) * np.floor(np.abs(selected)/.0005 + .5)
expected = np.bincount((bins + 100).astype(int), minlength=201)
np.testing.assert_array_equal(counts, expected)
np.testing.assert_array_equal(counts, counts[::-1])
np.testing.assert_allclose(rates, expected/(len(toy)*.0005))
assert classify(.450, np.nan, True, False) == NARROW
assert classify(.451, 6.) == PYRAMIDAL
assert classify(.451, 6.001) == WIDE
assert classify(.451, np.nan, True, False) == UNKNOWN
x = np.arange(.5, 50.1, .5)
p = np.array([30., 8., 40., .6, 2., .1, 1.2, 3.])
np.testing.assert_allclose(acg_model(x, p, True),
    approx_derivative(lambda params: acg_model(x, params), p), rtol=1e-4, atol=1e-5)
print('ACG, normalization, derivative and classification checks passed.')'''),
        md('''## Run all mice

Compute unsmoothed ACGs in 0.5-ms bins spanning ±50 ms from **all distinct spike
pairs**, normalized to conditional rate in Hz. Fit positive lags with the original
starting point. A second starting point measures label instability; its labels are
exported as a sensitivity. Convergence, R², bound hits and failures remain visible.
Broad-waveform neurons without a successful non-degenerate fit stay unclassified.'''),
        code('''units, bundle = run_analysis(DATA, OUT, SETTINGS, recompute=RECOMPUTE)
tables = summarize(units, OUT, SETTINGS)
display(tables['counts'])
display(tables['qc'])'''),
        md('''## Waveform and autocorrelogram summaries

The requested interneuron-versus-others figure shows all areas together and each
area separately. Curves are neuron medians; bands are interquartile ranges,
**not confidence intervals**. Each neuron contributes equally. Waveforms are
trough-aligned and normalized. ACGs are shown both normalized to each neuron's peak
for shape comparison and in conditional-rate Hz. No smoothing is applied.

Subtype summaries keep narrow and wide interneurons separate. Representative neurons
are selected nearest each subtype's median TTP and rise time among converged fits.
Population curves, every individual waveform/ACG, and unit identifiers are exported.
These class contrasts reflect the classification features and are not independent
validation. No anatomical density or confirmed inhibitory identity is inferred.'''),
        code('''from IPython.display import Image, Markdown, display

plot_results(units, bundle, tables, OUT)
for filename in ['classification_and_area_fractions.png',
                 'waveform_acg_summary.png', 'subtype_waveform_acg_summary.png',
                 'representative_neurons.png']:
    display(Image(filename=str(OUT / filename)))
display(tables['descriptive'].query("brain_area == 'all'"))'''),
        md('''## Paired area comparisons

Narrow-only fractions address the putative FS question; combined fractions address
all putative interneurons. Narrow-only denominators contain all valid waveforms;
combined-interneuron denominators contain classifiable recorded units within each
mouse and area. A failed broad-waveform ACG does not affect the narrow-only fraction.
Complete mouse triplets receive equal mouse weight. The analysis
uses 20,000 paired-mouse bootstrap replicates and exact sign-flip tests, with Holm
correction over the three area contrasts separately for each endpoint.
Intervals hold classification fixed and omit classifier uncertainty.'''),
        code('''for endpoint, (area, tests, mouse_fractions) in tables['areas'].items():
    display(Markdown('### ' + endpoint.replace('_', ' ')))
    display(area)
    display(tests)
display(tables['sensitivity'])'''),
        md('''## Inspect any individual neuron

Use `inspect_neuron(mouse, cluster_id)` after Run All. It displays the waveform,
the unsmoothed ACG, fitted curve and classification diagnostics for that unit.'''),
        code('''def inspect_neuron(mouse, cluster_id):
    found = units.index[(units.mouse == mouse) & (units.cluster_id == cluster_id)]
    if len(found) != 1:
        raise ValueError('Expected exactly one matching mouse / cluster ID.')
    idx = found[0]
    display(units.loc[[idx], ['mouse','brain_area','cluster_id','cell_type','ttp_ms',
                             'tau_rise_ms','fit_r2','fit_success','fit_bound_hit',
                             'alternative_cell_type','initialization_label_disagreement']])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(bundle['waveform_time_ms'], bundle['aligned_waveforms'][idx])
    ax[0].set(xlabel='Time from trough (ms)', ylabel='Trough-normalized voltage')
    ax[1].plot(bundle['acg_lag_ms'], bundle['acg_rate_Hz'][idx], label='Observed ACG')
    ax[1].plot(bundle['acg_lag_ms'][101:], bundle['fitted_positive_acg_Hz'][idx],
               '--', label='Triple-exponential fit')
    ax[1].set(xlabel='Lag (ms)', ylabel='Conditional rate (Hz)')
    ax[1].legend()
    fig.tight_layout()
    display(fig)
    plt.close(fig)

# Example after inspecting unit_classification.csv:
# inspect_neuron(mouse=1, cluster_id=...)'''),
        md('''## Save report and provenance

The report includes method adaptations, fit warnings, sensitivity results and the
original sources. The manifest records settings, input SHA256 hashes and package
versions. Check fit stability and transfer assumptions before biological conclusions.'''),
        code('''report = write_report(units, tables, OUT, SETTINGS)
report_display = report
for filename in ['waveform_acg_summary.png', 'subtype_waveform_acg_summary.png',
                 'representative_neurons.png']:
    report_display = report_display.replace('](' + filename + ')',
        '](' + OUT.name + '/' + filename + ')')
display(Markdown(report_display))
assert len(units) == len(bundle['raw_waveforms']) == len(bundle['acg_rate_Hz'])
assert units[['mouse', 'cluster_id']].duplicated().sum() == 0
assert set(units.cell_type) <= set(TYPES)
assert np.array_equal(bundle['acg_counts'], bundle['acg_counts'][:, ::-1])
print(f'All results saved to {OUT.resolve()}')''')])
    notebook = nb.v4.new_notebook(cells=cells)
    notebook.metadata.update(kernelspec=dict(display_name='Python 3 (ipykernel)',language='python',name='python3'),
                             language_info=dict(name='python',version='3.13'))
    nb.validate(notebook)
    path = ROOT/'Q7_Petersen2021.ipynb'
    nb.write(notebook,path)
    print(path)
    return path


if __name__ == '__main__':
    build()
