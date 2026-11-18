"""Build Q14 with the analysis implementation embedded as executable cells."""
from pathlib import Path
import argparse
import sys
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent

DESCRIPTIONS = {
    'Setup': '''STTC is calculated from exact spike times. `dt` is the coincidence **half-window**, not a bin width. Use 5, 10, 20, 50 and 100 ms. Defaults: 500-Hz LFP acquisition clock, resolution 1, ten Louvain starts, twenty neuron subsets per mouse-area, and 10,000 paired mouse bootstraps. All settings can be changed in the execution cell below.''',
    'Recording bounds and trial intervals': '''Use the full observation interval, normally from 0 to `LFP.shape[-1] / fs`, including silent periods. All three areas share boundaries. **Data audit: recording 2 has negative spike times and recording 12 has spikes after its LFP endpoint.** For these recordings, retain every spike using explicitly flagged estimated bounds extending to the observed spike extent. Unknown silent time beyond the spike extent cannot be recovered. A separate `full_recording_verified_bounds` sensitivity excludes these recordings. Supply verified `(mouse, start_seconds, stop_seconds)` tuples through `Settings.bounds_overrides` if acquisition metadata becomes available.

Trial intervals are included in the primary analysis. The optional intertrial sensitivity uses the complement of the union of `[trial_start, trial_end)`, clipped to observation boundaries. It includes time before and after the trials; it is not automatically spontaneous activity. Malformed trial boundaries disable that sensitivity for the recording and are reported.''',
    'STTC at multiple timescales, including disjoint kept intervals': r'''For spike trains A and B:

$$\mathrm{STTC}=\frac12\left[\frac{P_A-T_B}{1-P_AT_B}+\frac{P_B-T_A}{1-P_BT_A}\right].$$

`P_A` is the fraction of A spikes within ±dt of B; `T_B` is the union coverage of B's ±dt windows divided by observed time. Overlap is counted once. For intertrial periods, no match or tiled coverage crosses an excluded trial. We sum coincidence numerators and covered durations over kept intervals before normalizing, rather than averaging interval STTCs. Spike-empty kept intervals still contribute observation time. Completely silent neurons have undefined STTC and are excluded with their IDs reported.

Reference: [Cutts & Eglen (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4205553/). STTC does not remove task responses or slow shared rate modulation.''',
    'Graph construction and repeated modularity optimization': '''Each neuron is a node. Set diagonal weights to zero and retain `max(STTC, 0)` for each edge. This defines **positive functional associations**; it discards anticorrelations and does not infer anatomical connections.

For each graph, repeat weighted Louvain at resolution γ=1 and retain the highest Q. Compare that optimized Q between areas; do not minimize Q over partitions. Edgeless graphs are undefined, not assigned Q=0.

Three variants: (1) all active neurons, (2) match each mouse's smallest active area count and average twenty subset scores, and (3) retain the strongest positive weights at 20% connection density, with integer rounding. Variant 3 is unavailable for a mouse/timescale if any area lacks sufficient positive edges. Variants 2 and 3 check size and density separately. Small matched networks can be unstable.

[NetworkX Louvain documentation](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html).''',
    'Paired mouse-level inference': '''Average subset repetitions within each mouse-area first. Complete three-area mouse pairs receive equal weight. Report mouse-bootstrap 95% intervals, paired differences, and exact two-sided sign-flip tests. Holm correction spans the three contrasts at every timescale (15 tests per condition/variant). Confidence intervals are pointwise. Mice are independent biological units; optimizer runs and neuron subsets are technical repetitions. Sign-flip inference assumes symmetry of paired differences under the null.''',
    'End-to-end analysis and provenance': '''Read raw `.npy` inputs without modifying them; save STTC matrices, cluster IDs, retained intervals, unit counts, graph diagnostics, subset memberships, scores, and paired results under `q14_results/`. Cache validation checks settings, dependency versions, input paths/sizes/modification times, and analysis source hash. Full input content hashes are not calculated. A partial score file is a recovery artifact and is never used as a completed cache.''',
    'Figures and interpretation': '''Lower Q means weaker separation into communities relative to the modularity degree/strength null model. It is not simply lower average STTC. Q also depends on population size, edge distribution, timescale and resolution. A positive optimized Q alone is not a randomized-network significance test. Inspect all sensitivities before naming an area as consistently lowest.''',
}


def build(execute=False):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook()
    notebook.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
    notebook.cells = [md('''# Q14. In which brain area is modularity lowest?

**Use the entirety of each recording.** Construct within-area STTC networks at five timescales, optimize modularity, and compare areas across mice. Keep trial periods in the primary result; evaluate intertrial-only activity separately. Areas retain the anonymous labels 1, 2 and 3.

The scientific implementation is included below as executable notebook cells. Its matching source is `q14_analysis.py`; `build_q14_notebook.py` regenerates this notebook. Q4 and Q13 are unchanged.''')]
    source = (ROOT / 'q14_analysis.py').read_text(encoding='utf-8')
    for block in source.split('# %% ')[1:]:
        title, body = block.split('\n', 1)
        if title == 'CLI':
            continue
        if title == 'Setup':
            body = '%matplotlib inline\n' + body
        notebook.cells.extend([md('## ' + title + '\n\n' + DESCRIPTIONS[title]), code(body.strip())])
    notebook.cells.extend([
        md('''## Run or load the analysis

Run all cells. The first execution computes the full dataset and may take several minutes. Subsequent executions reuse results only when their provenance matches. Set `RECOMPUTE=True` to force a fresh run. Editing scientific function cells also forces recomputation when they differ from the helper source. Change `DATA` if your local data path differs. `fs` must match the acquisition metadata; the dataset notebooks use 500 Hz.'''),
        code('''from IPython.display import display, Markdown, Image

DATA = Path(r'C:\\Users\\Admin\\Documents\\Barcelona_Hackathon\\dataset')
OUT = ROOT / 'q14_results'
RECOMPUTE = False
SETTINGS = Settings(
    dt_ms=(5, 10, 20, 50, 100),
    fs=500.0,
    resolution=1.0,
    louvain_starts=10,
    subset_repeats=20,
    density=0.20,
    bootstrap_repeats=10000,
    seed=14,
    intertrial=True,
    bounds_overrides=(),
)

# Prevent edited notebook functions from silently reusing the helper's cache.
import ast
import inspect
canonical = ast.parse((ROOT / 'q14_analysis.py').read_text(encoding='utf-8'))
scientific_functions = [node for node in canonical.body if isinstance(node, ast.FunctionDef)
                        and node.name not in ('plot_results', 'write_report')]
changed_functions = []
for node in scientific_functions:
    live = ast.parse(inspect.getsource(globals()[node.name])).body[0]
    if ast.dump(live, include_attributes=False) != ast.dump(node, include_attributes=False):
        changed_functions.append(node.name)
if changed_functions:
    RECOMPUTE = True
    print('Notebook functions differ from helper; recomputing:', changed_functions)

results = run_analysis(DATA, OUT, SETTINGS, recompute=RECOMPUTE)
report = write_report(results, OUT, SETTINGS)
display(Markdown(report))'''),
        md('''## Modularity versus STTC timescale

Shading shows pointwise 95% mouse-bootstrap intervals. Each panel uses complete three-area mouse pairs. The second figure shows individual mice in gray and their area means in black.'''),
        code('''plot_results(results, OUT, SETTINGS)'''),
        md('''## Full-recording estimates and paired comparisons

Read the lowest-mean area alongside the paired differences and multiplicity-corrected p values. Inspect matched-neuron and fixed-density results before treating an area ranking as robust.'''),
        code('''display(results['area_summary'].query("condition == 'full_recording' and variant == 'all_positive'"))
display(results['paired_comparisons'].query("condition == 'full_recording' and variant == 'all_positive'"))
display(results['rankings'])'''),
        md('''## Acquisition, neuron, graph and interval checks

These tables expose excluded silent units, condition-specific matching sizes, actual edge density, failed networks and Louvain variability. Intertrial and full-recording populations can differ when units are silent in one condition.'''),
        code('''display(results['recording_qc'])
display(results['unit_qc'].groupby(['condition', 'area', 'included']).size().rename('n_units').to_frame())
display(results['repeat_scores'].groupby(['condition', 'variant', 'status']).size().rename('n_scores').to_frame())
display(results['per_mouse'])
display(results['unit_qc'].filter(regex='^condition$|^tiled_fraction_').groupby('condition').describe())
display(results['intervals'].head(20))

# Trial-boundary details explain any unavailable intertrial recording.
trial_checks = []
for folder in discover_recordings(DATA):
    trials = pd.read_csv(folder / 'trial_data.csv')
    boundaries = trials[['trial_start', 'trial_end']].to_numpy(float)
    finite = np.isfinite(boundaries).all(axis=1)
    valid = finite & (boundaries[:, 1] > boundaries[:, 0])
    trial_checks.append(pd.DataFrame({
        'mouse': int(folder.name), 'trial_row': np.arange(len(trials)),
        'trial_start': boundaries[:, 0], 'trial_end': boundaries[:, 1],
        'valid_boundary': valid,
        'status': np.where(~finite, 'nonfinite_boundary', np.where(valid, 'ok', 'end_not_after_start')),
    }))
trial_boundary_qc = pd.concat(trial_checks, ignore_index=True)
trial_boundary_qc.to_csv(OUT / 'trial_boundary_qc.csv', index=False)
display(trial_boundary_qc.groupby(['mouse', 'status']).size().rename('n_trials').to_frame())
display(trial_boundary_qc.loc[~trial_boundary_qc.valid_boundary])'''),
        md('''## Answer and robustness across analysis choices

The table below checks whether the lowest-mean area agrees across timescales and sensitivity variants. Intertrial-only results are a secondary behavioral-state comparison; the full-recording result answers the original question. If the ranking changes materially, report the dependence rather than selecting a favorable timescale.'''),
        code('''ranking = results['rankings']
display(ranking.pivot(index=['condition', 'variant'], columns='dt_ms', values='lowest_mean_area'))
primary_ranking = ranking.query("condition == 'full_recording' and variant == 'all_positive'")
if primary_ranking.tied_lowest.any():
    answer = 'Some primary comparisons have tied lowest means; inspect the ranking table.'
elif primary_ranking.lowest_mean_area.nunique() == 1:
    answer = f"Area {primary_ranking.lowest_mean_area.iloc[0]} has the lowest mean Q at every tested STTC half-window in the primary analysis."
else:
    answer = '**No single area has the lowest mean modularity at every tested timescale.** '
    pieces = []
    for area, group in primary_ranking.groupby('lowest_mean_area'):
        windows = ', '.join(str(dt) for dt in sorted(group.dt_ms))
        pieces.append(f'Area {area} is lowest at dt = {windows} ms')
    answer += '; '.join(pieces) + '.'
answer += ' These are descriptive mean rankings. A unique lowest area requires support from paired contrasts against both other areas and stability across graph and sampling choices.'
primary_tests = results['paired_comparisons'].query("condition == 'full_recording' and variant == 'all_positive'")
significant = primary_tests.loc[primary_tests.p_holm < .05]
if significant.empty:
    answer += ' No primary area contrast passes the across-timescale Holm correction at 0.05.'
else:
    contrasts = []
    for row in significant.itertuples():
        lower, higher = (row.area_a, row.area_b) if row.difference < 0 else (row.area_b, row.area_a)
        contrasts.append(f'Area {lower} < Area {higher} at dt = {row.dt_ms} ms (Holm p = {row.p_holm:.4g})')
    answer += ' Corrected primary contrasts below 0.05: ' + '; '.join(contrasts) + '.'
display(Markdown(answer))
(OUT / 'report.md').write_text(report + '\\n## Computed conclusion\\n\\n' + answer + '\\n', encoding='utf-8')
print('Tables, STTC matrices, figures, settings and report:', OUT.resolve())'''),
        md('''## Numerical and coverage audit

Verify that full-recording counts retain every raw spike, matrix diagonals and symmetry are correct, score keys are unique, and statistical outputs remain within their valid ranges. The standalone scientific tests additionally compare STTC directly with Q4 and an independent interval-union calculation.'''),
        code('''qc = results['recording_qc']
units = results['unit_qc']
full = units.query("condition == 'full_recording'")
for folder in discover_recordings(DATA):
    mouse = int(folder.name)
    assert full.loc[full.mouse == mouse, 'n_spikes'].sum() == np.load(folder / 'spikes.npy', mmap_mode='r').size
archive_paths = [OUT / 'sttc_matrices' / f'mouse_{row.mouse}_area_{area}_{row.condition}.npz'
                 for row in qc.itertuples() for area in AREAS]
for archive_path in archive_paths:
    with np.load(archive_path) as archive:
        matrix = archive['sttc']
        assert matrix.shape[0] == len(SETTINGS.dt_ms)
        np.testing.assert_allclose(matrix, matrix.transpose(0, 2, 1), atol=1e-12)
        assert np.isfinite(matrix).all()
        assert ((matrix >= -1 - 1e-12) & (matrix <= 1 + 1e-12)).all()
        np.testing.assert_allclose(np.diagonal(matrix, axis1=1, axis2=2), 1.)
scores = results['repeat_scores']
assert not scores.duplicated(['condition', 'variant', 'dt_ms', 'mouse', 'area', 'repeat']).any()
paired = results['paired_comparisons']
assert paired.p.between(0, 1).all() and paired.p_holm.between(0, 1).all()
assert (paired.p_holm >= paired.p - 1e-12).all()
assert (qc.analyzed_s > 0).all()
print('Q14 numerical and full-spike coverage audit passed.')'''),
    ])
    nbf.validate(notebook)
    target = ROOT / 'Q14.ipynb'
    nbf.write(notebook, target)
    if execute:
        manager = KernelManager(kernel_name='python3')
        manager.kernel_spec.argv[0] = sys.executable
        client = NotebookClient(notebook, km=manager, timeout=None, resources={'metadata': {'path': str(ROOT)}})
        try:
            client.execute()
        finally:
            # Preserve traceback and completed outputs if execution fails.
            nbf.write(notebook, target)
    print(f'Wrote {target} ({len(notebook.cells)} cells; execute={execute})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    build(args.execute)
