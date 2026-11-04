"""Build an executed Q13 notebook and copy downloads into the interactive site."""
from pathlib import Path
import argparse
import shutil
import sys
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent


def build(execute=True):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata['kernelspec'] = dict(display_name='Python 3 (con2phys)', language='python', name='python3')
    nb.cells = [
        md('''# Q13. In which brain area is the dimensionality of neural activity highest?

Use the segments from **stimulus presentation to outcome**. This notebook reports participation ratios, paired mouse-level statistics, task-interval QC, and controls for neuron count, physical bin width and trial duration. Areas are anonymous; no anatomical names are available.'''),
        code('''from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image, IFrame
import q13_analysis as analysis

RECOMPUTE = False
DATA, OUT = analysis.DATA, analysis.OUT
if RECOMPUTE or not (OUT / 'report.md').exists():
    analysis.main(DATA, OUT)

summary = pd.read_csv(OUT / 'area_summary.csv', dtype={'n_setting': str})
paired = pd.read_csv(OUT / 'paired_comparisons.csv', dtype={'n_setting': str})
per_mouse = pd.read_csv(OUT / 'per_mouse.csv', dtype={'n_setting': str})
qc = pd.read_csv(OUT / 'trial_qc.csv')
report = (OUT / 'report.md').read_text(encoding='utf-8')
display(Markdown(report.split('## Task intervals')[0]))'''),
        md('''## Task events and interval audit

`trial_start → stim_start → outcome → trial_end`. The Q13 interval is `[stim_start, outcome)`: stimulus presentation until reward or punishment. The stimulus offset and finer behavioral events are unknown. Early, middle and late thirds are relative-time partitions, not inferred task stages.

Primary QC uses finite ordered nonoverlapping trials, the observed spike span, a 30-s cap on each phase, and a common 100-ms minimum analysis interval. The uncapped sensitivity retains long intervals that pass all other timing rules. No trial is selected by A, B, C or neural response.'''),
        code('''display(pd.read_csv(OUT / 'recording_qc.csv'))
display(qc.groupby('status').size().rename('trials').to_frame())
display(qc.loc[qc.primary_keep, ['foreperiod_s','stimulus_to_outcome_s','post_outcome_s']]
        .describe(percentiles=[.05,.25,.5,.75,.95,.99]))
display(pd.read_csv(OUT / 'trial_category_counts.csv').groupby(
    ['variable_C','primary_keep'], dropna=False).n_trials.sum().unstack(fill_value=0))
display(Image(filename=str(OUT / 'intervals_and_spectra.png')))'''),
        md('''## Compute participation ratio

Rows are physical-time bins and columns are neurons. Each trial has equal total weight. Center each neuron by its weighted mean; form the weighted covariance C. **PR = (tr C)² / tr(C²) = (Σλ)² / Σλ²**. Multiplying all counts by a common rate scale leaves PR unchanged. This is total observed linear dimensionality, including spike noise.

The code below is executable and checks PR against eigenvalues on a synthetic population. The full raw-data implementation is in `q13_analysis.py`; set `RECOMPUTE=True` above to run it.'''),
        code('''import inspect
display(Markdown('```python\\n' + inspect.getsource(analysis.bin_activity) + '\\n' +
                 inspect.getsource(analysis.covariance) + '\\n' +
                 inspect.getsource(analysis.participation_ratio) + '\\n```'))
rng = np.random.default_rng(13)
synthetic = rng.normal(size=(2000, 5)) @ np.diag([1, 1, 2, 3, 4])
C = analysis.covariance(synthetic)
eigenvalues = np.linalg.eigvalsh(C)
assert np.isclose(analysis.participation_ratio(C), eigenvalues.sum()**2 / np.sum(eigenvalues**2))
print('Synthetic PR:', analysis.participation_ratio(C))'''),
        md('''## Primary comparison and paired inference

Exactly five neurons per area are available in every mouse. Average 100 random subset PRs within each mouse-area before computing means and paired contrasts. Trials, bins and subsets are not biological replicates. Confidence intervals use 10,000 paired mouse resamples; exact two-sided sign flips and Holm correction cover the three primary area contrasts.'''),
        code('''display(Image(filename=str(OUT / 'dimensionality.png')))
display(analysis.is_primary(summary))
display(analysis.is_primary(paired))
display(analysis.is_primary(per_mouse).pivot(index='mouse', columns='area', values='pr'))'''),
        md('''## Bin width, neuron count and representation controls

The 10/20/50/100-ms comparisons use a common trial cohort. Count curves at N=3/5/10/20 use only mice with sufficient units in every area; their cohorts change with N. `within_mouse_min` matches counts separately within each mouse. `all` is descriptive and uses unequal populations.

Other controls examine square-root counts, correlation covariance, equal bin weighting, a fixed 500-bin time-weighted sample and uncapped intervals. These are distinct estimands. Early/middle/late thirds use 20-ms bins and the primary trials.'''),
        code('''display(summary.pivot_table(index=['variant','segment','bin_ms','n_setting','n_mice'],
                            columns='area', values='mean').round(3))
display(pd.read_csv(OUT / 'bin_qc.csv'))
display(per_mouse.groupby(['variant','segment','bin_ms','n_setting']).mouse.unique().to_frame('mouse_cohort'))
units = pd.read_csv(OUT / 'unit_qc.csv')
display(units.groupby('area').agg(n_units=('cluster_id','size'), constant_units=('zero_variance','sum')))'''),
        md('''## Interactive plot explorer

Open **[q13_site/dist/index.html](q13_site/dist/index.html)** in a browser. It works offline and contains interactive plot and parameter selection, paired statistics, methodology and downloadable results. The embedded preview may depend on notebook browser restrictions.'''),
        code('''site = Path('q13_site/dist/index.html')
if site.exists():
    display(IFrame(src=str(site), width='100%', height=780))
else:
    print('Run python build_q13_site.py to build the explorer.')'''),
        md('## Complete report'),
        code('''display(Markdown('\\n'.join(line for line in report.splitlines() if not line.startswith('!['))))'''),
        md('''## Audit and provenance

The checks below verify complete paired primary results, the PR bound, identical selected observation counts across areas, and the saved eigenspectra. Synthetic scientific invariants are covered by `python -m unittest test_q13_analysis.py`. Raw input hashes and source/software settings are exported.'''),
        code('''display(json.loads((OUT / 'configuration.json').read_text(encoding='utf-8')))
display(pd.read_csv(OUT / 'input_manifest.csv'))
repeats = pd.read_csv(OUT / 'repeat_scores.csv', dtype={'n_setting': str})
primary = analysis.is_primary(repeats)
assert primary.mouse.nunique() == 18
assert len(primary) == 18 * 3 * analysis.REPEATS
assert primary.pr.notna().all()
assert ((primary.pr >= 1-1e-9) & (primary.pr <= 5+1e-9)).all()
assert primary.groupby('mouse').n_bins.nunique().eq(1).all()
assert primary.groupby('mouse').n_trials.nunique().eq(1).all()
spectra = pd.read_csv(OUT / 'eigenspectra.csv')
spectral_pr = spectra.groupby(['mouse','area','repeat']).fraction.apply(lambda v: 1/np.sum(v*v))
saved_pr = primary.set_index(['mouse','area','repeat']).pr
np.testing.assert_allclose(spectral_pr.sort_index(), saved_pr.sort_index())
assert len(analysis.is_primary(paired)) == 3
print('Q13 numerical and pairing audit passed.')''')]
    nbf.validate(nb)
    target = ROOT / 'Q13.ipynb'
    nbf.write(nb, target)
    if execute:
        manager = KernelManager(kernel_name='python3')
        manager.kernel_spec.argv[0] = sys.executable
        NotebookClient(nb, km=manager, timeout=1800, resources={'metadata': {'path': str(ROOT)}}).execute()
        nbf.validate(nb)
        nbf.write(nb, target)
    downloads = ROOT / 'q13_site/dist/downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    for name in ['Q13.ipynb','q13_analysis.py','test_q13_analysis.py']:
        shutil.copy2(ROOT/name, downloads/name)
    print(target)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--no-execute', action='store_true')
    build(not p.parse_args().no_execute)
