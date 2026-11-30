"""Build the final notebooks. Analysis code is embedded, never imported by them."""
from pathlib import Path
import ast
import json
import shutil
import sys
import os
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final"
REFERENCE = json.loads((FINAL / "questionnaire_reference.json").read_text(encoding="utf-8"))
NOTEBOOKS = {}


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


IMPORTS = r'''
from pathlib import Path
from itertools import combinations
from decimal import Decimal
import os, json, re, hashlib, platform, time, warnings
import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits
get_ipython().run_line_magic('matplotlib', 'inline')
thread_limit = threadpool_limits(limits=1)
ROOT = Path.cwd()
if ROOT.name == 'final':
    ROOT = ROOT.parent
assert (ROOT / 'Formozov_questionnaire_final_optimized.pdf').is_file()
DATA = Path(os.environ.get('CON2PHYS_DATA', r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset'))
assert DATA.is_dir(), f'Set CON2PHYS_DATA to the local dataset: {DATA}'
AREAS = (1, 2, 3)
FS = 500.0
EVENTS = ['trial_start', 'stim_start', 'outcome', 'trial_end']
FOLDERS = []
for mouse_id, outer in sorted((int(p.name), p) for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()):
    folder = outer if (outer / 'spikes.npy').is_file() else outer / outer.name
    assert (folder / 'spikes.npy').is_file(), folder
    FOLDERS.append(folder)
assert len(FOLDERS) == 18
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10})
print('Python', platform.python_version(), '| NumPy', np.__version__, '| pandas', pd.__version__, '| SciPy', scipy.__version__)
print('Data:', DATA, '| recordings:', len(FOLDERS))
'''

# These statements are copied into each notebook, with no custom functions.
LOAD_SPIKES = r'''
mouse = int(folder.name)
times = np.load(folder / 'spikes.npy').ravel().astype(float)
clusters = np.load(folder / 'clusters.npy').ravel()
meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()  # trusted local dictionary
ids = np.asarray(meta['cluster_id']).ravel()
areas = np.asarray(meta['brain_area']).ravel().astype(int)
assert len(times) == len(clusters) and np.isfinite(times).all()
assert len(ids) == len(areas) and len(np.unique(ids)) == len(ids)
assert np.isin(clusters, ids).all() and np.isin(areas, AREAS).all()
order = np.argsort(clusters, kind='stable')
group_ids, group_times = clusters[order], times[order]
trains = [np.sort(group_times[np.searchsorted(group_ids, cid, side='left'):
                              np.searchsorted(group_ids, cid, side='right')]) for cid in ids]
'''

TRIAL_QC = r'''
trials = pd.read_csv(folder / 'trial_data.csv')
events = trials[EVENTS].to_numpy(float)
status = np.full(len(trials), 'ok', dtype=object)
starts = np.unique(events[np.isfinite(events[:, 0]), 0])
next_index = np.searchsorted(starts, events[:, 0], side='right')
following = np.full(len(trials), np.inf)
use = next_index < len(starts)
following[use] = starts[next_index[use]]
checks = [
    (~np.isfinite(events).all(axis=1), 'nonfinite_event'),
    (~(np.diff(events, axis=1) > 0).all(axis=1), 'invalid_event_order'),
    (trials.trial_start.duplicated().to_numpy(), 'duplicate_trial_start'),
    (trials.stim_start.duplicated().to_numpy(), 'duplicate_stimulus'),
    ((events[:, 0] < times.min()) | (events[:, 3] > times.max()), 'outside_observed_spike_span'),
    (events[:, 3] > following + 1e-9, 'overlaps_next_trial'),
    ((np.diff(events, axis=1) > 30).any(axis=1), 'phase_longer_than_cap'),
]
for mask, reason in checks:
    status[(status == 'ok') & mask] = reason
'''

STATS = r'''
# One row per independent mouse; all three measurements travel together.
assert len(wide) >= 3 and wide.shape[1] == 3 and np.isfinite(wide.to_numpy()).all()
values = wide.to_numpy(float)
n = len(values)
rng = np.random.default_rng(SEED)
indices = rng.integers(0, n, size=(N_BOOT, n))
ci_seed = globals().get('CI_SEED', SEED)
ci_indices = indices if ci_seed == SEED else np.random.default_rng(ci_seed).integers(0,n,size=(N_BOOT,n))
boot = values[ci_indices].mean(axis=1)
ci = np.quantile(boot, [.025, .975], axis=0)
if CI_METHOD == 'BCa':
    from scipy.stats import bootstrap
    paired_differences=np.column_stack([values[:,i]-values[:,j] for i,j in combinations(range(3),2)])
    measurements=np.column_stack([values,paired_differences])
    interval = bootstrap((measurements,), np.mean, axis=0, vectorized=True,
                         n_resamples=N_BOOT, batch=2000, method='BCa',
                         rng=np.random.default_rng(SEED)).confidence_interval
    ci = np.array([interval.low[:3], interval.high[:3]])
    contrast_ci = dict(zip(combinations(range(3),2),zip(interval.low[3:],interval.high[3:])))
summary = pd.DataFrame({'label': list(wide.columns), 'mean': values.mean(axis=0),
                        'ci_low': ci[0], 'ci_high': ci[1], 'n_mice': n})
test_rows = []
for i, j in combinations(range(3), 2):
    d = values[:, i] - values[:, j]
    delta = boot[:, i] - boot[:, j]
    if TEST == 'signflip':
        extreme = 0
        for start in range(0, 2**n, 4096):
            bits = np.arange(start, min(start + 4096, 2**n), dtype=np.uint64)
            signs = 2 * ((bits[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(float) - 1
            extreme += np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
        p = extreme / 2**n
    else:
        se = d.std(ddof=1) / np.sqrt(n)
        null = (d - d.mean())[indices]
        null_se = null.std(axis=1, ddof=1) / np.sqrt(n)
        null_mean = null.mean(axis=1)
        null_t = np.divide(np.abs(null_mean), null_se,
                           out=np.where(np.abs(null_mean) < 1e-15, 0., np.inf), where=null_se > 0)
        observed_t = abs(d.mean()) / se if se > 0 else (0. if d.mean() == 0 else np.inf)
        p = (1 + np.count_nonzero(null_t >= observed_t - 1e-12)) / (N_BOOT + 1)
    test_rows.append({'label_a': wide.columns[i], 'label_b': wide.columns[j],
                      'difference': d.mean(), 'ci_low': contrast_ci[(i,j)][0] if CI_METHOD=='BCa' else np.quantile(delta, .025),
                      'ci_high': contrast_ci[(i,j)][1] if CI_METHOD=='BCa' else np.quantile(delta, .975), 'p': p})
tests = pd.DataFrame(test_rows)
order = np.argsort(tests.p.to_numpy())
adjusted = np.empty(3)
adjusted[order] = np.minimum(1., np.maximum.accumulate(tests.p.to_numpy()[order] * np.arange(3, 0, -1)))
tests['p_holm'] = adjusted
tests['reject_holm'] = tests.p_holm < .05
display(summary)
display(tests)
'''

ANSWER = r'''
best_index = int(summary['mean'].argmin() if LOWER_IS_BETTER else summary['mean'].argmax())
leader = summary.iloc[best_index]['label']
contrasts = tests.loc[(tests.label_a == leader) | (tests.label_b == leader)]
supported = len(contrasts) == 2 and contrasts.reject_holm.all()
for row in contrasts.itertuples():
    effect = row.difference if row.label_a == leader else -row.difference
    supported = bool(supported and (effect < 0 if LOWER_IS_BETTER else effect > 0))
computed_choice = best_index + 1 if supported else 4
answer = f'Descriptive leader: {leader}. ' + ('Both Holm-adjusted contrasts support this leader.' if supported else 'A unique leader is not established by both Holm-adjusted contrasts.')
display(Markdown('**' + answer + '**'))
'''

PLOT = r'''
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
for row in values:
    ax.plot(range(3), row, color='0.6', alpha=.35, linewidth=.7)
ax.errorbar(range(3), summary['mean'],
            yerr=[summary['mean'] - summary.ci_low, summary.ci_high - summary['mean']],
            fmt='o', capsize=4, color='#176b91', linewidth=2)
ax.set(xticks=range(3), xticklabels=summary.label.astype(str), ylabel=UNITS,
       title='Equal-mouse means and pointwise 95% bootstrap intervals')
plt.show()
'''

COMPARE = r'''
# The PDF form values are embedded above; they are never used to fit the data.
entries = list(REFERENCE['fields'].values())
audit_rows = []
for i, row in enumerate(summary.itertuples()):
    for field, offset in [('mean', 0), ('ci_low', 1), ('ci_high', 1)]:
        literal = entries[3*i + offset].replace('\u2212', '-').replace('−', '-')
        tokens = re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', literal)
        expected = np.nan
        tolerance = np.nan
        if tokens:
            token = tokens[0 if field != 'ci_high' else 1]
            scale = 1.
            suffix = re.search(r'\]\s*([eE][-+]?\d+)', literal)
            if suffix:
                scale = float('1' + suffix.group(1))
            expected = float(token) * scale
            tolerance = float(Decimal(10) ** Decimal(Decimal(token).as_tuple().exponent)) * abs(scale) / 2
        actual = float(getattr(row, field))
        both_missing = not np.isfinite(expected) and not np.isfinite(actual)
        matches = both_missing or (np.isfinite(actual) and np.isfinite(expected) and abs(actual - expected) <= tolerance + abs(expected)*1e-12)
        audit_rows.append({'label': row.label, 'quantity': field, 'questionnaire': expected,
                           'computed': actual, 'difference': actual - expected,
                           'rounding_tolerance': tolerance, 'matches_printed_precision': bool(matches)})
audit = pd.DataFrame(audit_rows)
choice_matches = computed_choice == REFERENCE['choice_index']
display(Markdown(f"Questionnaire option: **{REFERENCE['choice_index']}**; computed option: **{computed_choice}**; agreement: **{choice_matches}**."))
display(audit)
print('Method / interpretation audit:', METHOD_AUDIT)
OUT.mkdir(parents=True, exist_ok=True)
summary.to_csv(OUT / 'estimates.csv', index=False)
tests.to_csv(OUT / 'paired_tests.csv', index=False)
audit.to_csv(OUT / 'questionnaire_comparison.csv', index=False)
(OUT / 'answer.json').write_text(json.dumps({
    'question': QUESTION, 'questionnaire_choice': REFERENCE['choice_index'],
    'computed_choice': int(computed_choice), 'choice_matches': bool(choice_matches),
    'questionnaire_convention_choice': int(globals().get('descriptive_choice', computed_choice)),
    'numeric_fields_matching': int(audit.matches_printed_precision.sum()),
    'numeric_fields_total': len(audit), 'answer': answer, 'method_audit': METHOD_AUDIT,
    'n_mice': int(summary.n_mice.max()), 'data_root': str(DATA),
}, indent=2), encoding='utf-8')
'''


def setup(q, seed, n_boot=10000, test="signflip", ci="percentile", units="dimensionless", lower=False):
    return code(IMPORTS + f"\nQUESTION = {q}\nREFERENCE = {REFERENCE[q-1]!r}\nSEED = {seed}\nN_BOOT = {n_boot}\nTEST = {test!r}\nCI_METHOD = {ci!r}\nUNITS = {units!r}\nLOWER_IS_BETTER = {lower}\nOUT = ROOT / 'final' / 'results' / 'Q{q}'\n")


def finish(q, cells, method):
    cells += [md("Compare with the completed questionnaire. The table checks each numeric field at its printed precision. Confidence intervals are pointwise; a mismatch is reported even when it is small. The selected option requires corrected support against both alternatives unless explicitly qualified below."), code(f"METHOD_AUDIT = {method!r}\n" + COMPARE)]
    NOTEBOOKS[q] = cells


cells = [md("""
# Q1. Lowest firing rate over the entire recording

Linear, executable analysis of all 18 animals. Count spikes per neuron and divide by the supplied recording duration; average neurons within mouse/area, then give each mouse equal weight. Use 10,000 paired mouse bootstrap draws (seed 42) and null-centered bootstrap-t tests, Holm-corrected across three contrasts. No trial intervals are excluded. These are recorded-unit averages, not estimates of the whole anatomical population.
"""), setup(1, 42, test="bootstrap", units="Hz", lower=True), md("Count spikes and retain the duration supplied in the original compiled dataset."), code(r'''
spikes = pd.read_pickle(DATA / 'output' / 'full_dataset.pkl')
unit_rates = spikes.groupby(['num_rec', 'brain_area', 'clusters']).agg(
    n_spikes=('spikes', 'size'), duration_s=('len_rec', 'first')).reset_index()
assert unit_rates.duration_s.gt(0).all()
unit_rates['rate_hz'] = unit_rates.n_spikes / unit_rates.duration_s
unit_rates['num_rec'] = unit_rates.num_rec.astype(str)
wide = unit_rates.groupby(['num_rec', 'brain_area']).rate_hz.mean().unstack().reindex(columns=AREAS).sort_index()
display(unit_rates)
display(wide)
del spikes
'''), md("Resample complete mice and test their paired differences."), code(STATS), code(ANSWER), code(PLOT)]
finish(1, cells, "Matches the questionnaire estimator. The compiled spike table is the original Q1 input; current raw spike files are audited separately in 00_Verification.ipynb.")

cells = [md("""
# Q2. Highest broadband LFP power, 1–100 Hz

Use every channel and the full recording for all 18 mice. Compute Welch spectra with NeuroDSP, 2-s Hann windows, and integrate absolute power over 1–100 Hz. Average powers within mouse/area. The paired mouse BCa intervals use 50,000 draws (seed 2); paired null-centered bootstrap-t tests receive Holm correction. Physical LFP calibration is unavailable, so report squared input units. Channels, windows and frequency bins are not independent mice.
"""), setup(2, 2, 50000, "bootstrap", "BCa", "(LFP input units)^2"), code(r'''
from neurodsp.spectral import compute_spectrum, compute_absolute_power
channel_rows = []
for folder in FOLDERS:
    mouse = int(folder.name)
    for area in AREAS:
        raw = np.load(folder / f'lfp_{area}.npy', mmap_mode='r')
        if raw.ndim == 1:
            raw = raw[None, :]
        for channel in range(len(raw)):
            x = np.asarray(raw[channel], float)
            assert np.isfinite(x).all()
            f, psd = compute_spectrum(x, FS, method='welch', avg_type='mean',
                                      window='hann', nperseg=min(1000, len(x)))
            band_f = np.r_[1., f[(f > 1.) & (f < 100.)], 100.]
            band_psd = np.interp(band_f, f, psd)
            widths = np.diff(band_f)
            weights = np.r_[widths[0]/2, (widths[:-1] + widths[1:])/2, widths[-1]/2]
            power = compute_absolute_power(band_f, band_psd * weights, (1., 100.))
            channel_rows.append({'mouse': mouse, 'area': area, 'channel': channel, 'power': power})
    print('Mouse', mouse, 'complete', flush=True)
channel_power = pd.DataFrame(channel_rows)
wide = channel_power.groupby(['mouse', 'area']).power.mean().unstack().reindex(columns=AREAS).sort_index()
display(wide)
'''), code(STATS), code(ANSWER), code(PLOT)]
finish(2, cells, "The PDF selects Area 3, but its numeric rows for Areas 1 and 3 are reversed relative to the original analysis. No channels or animals are removed for line noise. Current raw-file changes can also change the reproduced values; see 00_Verification.ipynb.")

cells = [md("""
# Q4. Within-area spike interactions at ±100 ms

Compute STTC for every pair of recorded neurons over the common observed spike span of each mouse. Tiled coverage counts overlapping windows once; coincidences use the nearest spike in the other train. Average pairs within area/mouse before inference. Use 50,000 paired mouse draws, BCa intervals and null-centered bootstrap-t tests, Holm-corrected over three contrasts. The half-window is 100 ms (a 200-ms coincidence span).
"""), setup(4, 4, 50000, "bootstrap", "BCa", "STTC (dimensionless)"), code(r'''
df = pd.read_pickle(DATA / 'output' / 'full_dataset.pkl')
matrix_rows, pair_rows = [], []
DT = .100
for mouse, group in df.groupby('num_rec'):
    start, stop = group.spikes.min(), group.spikes.max()
    for area, ag in group.groupby('brain_area'):
        trains = [np.sort(g.spikes.to_numpy(float)) for _, g in ag.groupby('clusters')]
        tiles = []
        for train in trains:
            left, right = np.maximum(train - DT, start), np.minimum(train + DT, stop)
            previous = np.r_[start, np.maximum.accumulate(right)[:-1]]
            tiles.append(np.maximum(0, right - np.maximum(left, previous)).sum() / (stop - start))
        matrix = np.eye(len(trains))
        for i, j in combinations(range(len(trains)), 2):
            proportions = []
            for a, b in [(trains[i], trains[j]), (trains[j], trains[i])]:
                ix = np.searchsorted(b, a)
                nearest = np.minimum(abs(a - b[np.clip(ix, 0, len(b)-1)]),
                                     abs(a - b[np.clip(ix-1, 0, len(b)-1)]))
                proportions.append(np.mean(nearest <= DT))
            p, t = np.array(proportions), np.array([tiles[j], tiles[i]])
            denominator = 1 - p*t
            terms = np.divide(p-t, denominator, out=np.ones(2), where=denominator != 0)
            value = terms.mean()
            matrix[i, j] = matrix[j, i] = value
            pair_rows.append({'mouse': mouse, 'area': area, 'unit_i': i, 'unit_j': j, 'sttc': value})
        assert np.allclose(matrix, matrix.T) and np.max(np.abs(matrix)) <= 1 + 1e-12
        matrix_rows.append({'mouse': mouse, 'area': area, 'n_neurons': len(trains), 'sttc': matrix})
    print('Mouse', mouse, 'complete', flush=True)
pair_scores = pd.DataFrame(pair_rows)
wide = pair_scores.groupby(['mouse', 'area']).sttc.mean().unstack().reindex(columns=AREAS).sort_index()
del df
display(wide)
'''), code(STATS), code(ANSWER), code(PLOT)]
finish(4, cells, "The questionnaire means match the original STTC estimator, but its printed CIs do not match the saved BCa CIs. Its statement Area 2 versus Area 1 p≈0.04 is tested here; failure to beat Area 3 still prevents a unique strongest-area answer.")

# Q7 needs only the narrow-waveform branch of Petersen's classifier.
cells = [md("""
# Q7. Density of putative fast-spiking interneurons

Use the narrow-waveform branch of the existing Petersen adaptation: baseline-subtract, orient the dominant waveform extremum negative, cubic-spline upsample from 30 to 120 kHz, and measure trough-to-following-positive-peak time (TTP). A valid waveform with TTP ≤0.450 ms is a putative FS candidate. Density is the candidate percentage among valid waveforms within each mouse/area; it is not a tissue density or verified cell identity.

The ACG-rise-time branch separates **wide** interneurons from other wide cells and cannot change the narrow-only answer; it is therefore unnecessary for this question. The PDF's strict `<0.45` wording differs from the existing implementation's `≤0.45`; the boundary sensitivity is printed below. No custom functions are defined.
"""), setup(7, 7, 20000, units="% valid-waveform units"), code(r'''
from scipy.interpolate import CubicSpline
unit_rows = []
for folder in FOLDERS:
    mouse = int(folder.name)
    meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
    ids = np.asarray(meta['cluster_id']).ravel()
    areas = np.asarray(meta['brain_area']).ravel().astype(int)
    waves = np.load(folder / 'waveforms.npy')
    assert len(waves) == len(ids)
    for cid, area, raw in zip(ids, areas, waves):
        raw = np.asarray(raw, float).ravel()
        valid = np.isfinite(raw).all() and len(raw) >= 4 and np.ptp(raw) > 1e-12
        ttp = np.nan
        reason = 'nonfinite_or_flat'
        if valid:
            v = raw - np.median(raw[:20])
            if abs(v.max()) > abs(v.min()):
                v = -v
            coarse_t = np.arange(len(v)) / 30000 * 1000
            fine_t = np.arange((len(v)-1)*4+1) / 120000 * 1000
            fine = CubicSpline(coarse_t, v)(fine_t)
            trough = int(np.argmin(fine))
            valid = 4 <= trough < len(fine)-4
            reason = 'edge_trough'
            if valid:
                peak = trough + 1 + int(np.argmax(fine[trough+1:]))
                valid = peak != len(fine)-1 and fine[peak] > 0
                reason = 'missing_or_edge_rebound'
                if valid:
                    ttp = fine_t[peak] - fine_t[trough]
                    reason = 'ok'
        unit_rows.append({'mouse': mouse, 'area': area, 'cluster_id': cid,
                          'ttp_ms': ttp, 'valid': valid, 'reason': reason,
                          'narrow': bool(valid and ttp <= .450 + 1e-12),
                          'strict_narrow': bool(valid and ttp < .450 - 1e-12)})
units = pd.DataFrame(unit_rows)
print('Waveform QC:', units.reason.value_counts().to_dict())
print('Units changing under < rather than <=:', int((units.narrow != units.strict_narrow).sum()))
display(units)
wide = (100 * units.loc[units.valid].groupby(['mouse', 'area']).narrow.mean()).unstack().reindex(columns=AREAS).sort_index()
OUT.mkdir(parents=True,exist_ok=True)
units.to_csv(OUT/'unit_waveform_classification.csv',index=False)
'''), code(STATS), code(ANSWER), code(PLOT)]
finish(7, cells, "The PDF Area 1 mean is 25.91%; the original computation is 25.9408935% (25.94% rounded). The area-3 upper CI is also truncated to 49.98 instead of rounding 49.98735 to 49.99. Narrow-waveform labels remain putative.")


def write_notebooks():
    backup = FINAL / '_previous_notebooks'
    for q, cells in NOTEBOOKS.items():
        if len(sys.argv) > 1 and str(q) not in sys.argv[1:]:
            continue
        path = FINAL / f'Q{q}.ipynb'
        if path.exists() and not (backup / path.name).exists():
            backup.mkdir(exist_ok=True)
            shutil.copy2(path, backup / path.name)
        nb = nbf.v4.new_notebook(cells=cells)
        if os.environ.get('FINAL_PRESERVE_OUTPUTS') == '1' and path.exists():
            previous = nbf.read(path, as_version=4)
            previous_cells = {cell.source: cell for cell in previous.cells if cell.cell_type == 'code'}
            for cell in nb.cells:
                if cell.cell_type == 'code' and cell.source in previous_cells:
                    cell.outputs = previous_cells[cell.source].get('outputs', [])
                    cell.execution_count = previous_cells[cell.source].get('execution_count')
        nb.metadata.kernelspec = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
        nb.metadata.language_info = {'name': 'python', 'version': platform_version}
        for cell in nb.cells:
            if cell.cell_type == 'code':
                tree = ast.parse(cell.source)
                assert not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)) for n in ast.walk(tree)), (q, cell.source[:100])
        nbf.write(nb, path)
        print('Built', path.relative_to(ROOT), len(cells), 'cells')


platform_version = '3.13'

# Input audit: current raw data are compared with the original run's hashes.
AUDIT_CELLS = [md("""
# Raw-input audit and questionnaire verification

This notebook records the inputs used for the new final notebooks and compares their SHA-256 hashes with the historical runs. It also extracts the actual **form field values** and radio-button appearance states from the optimized PDF; ordinary PDF text extraction omits the filled answers. The current data are never replaced with historical files to improve agreement.

The 15 scientific questions are reproducible analyses. Pages 16–18 contain participant difficulty, confidence and expected-consensus ratings; these are subjective responses and cannot be verified from neural data. They are retained in the form-field audit only.
"""), code(IMPORTS), code(r'''
from pypdf import PdfReader
pdf = ROOT / 'Formozov_questionnaire_final_optimized.pdf'
reader = PdfReader(pdf, strict=False)
questions, form_rows = [], []
for page_index, page in enumerate(reader.pages):
    fields, choice, button_index = {}, None, 0
    for reference in page.get('/Annots', []):
        item = reference.get_object()
        parent = item.get('/Parent')
        parent = parent.get_object() if parent else {}
        name = str(item.get('/T', parent.get('/T', '')))
        value = str(item.get('/V', parent.get('/V', '')))
        state = str(item.get('/AS', '')).strip('/')
        form_rows.append({'page': page_index+1, 'field': name, 'value': value, 'appearance': state})
        if 'choice' in name:
            button_index += 1
            if state not in ('Off', ''):
                choice = button_index
        elif 'field' in name:
            fields[name] = value
    if page_index < 15:
        questions.append({'question': page_index+1, 'text': page.extract_text(),
                          'choice_index': choice, 'fields': fields})
display(pd.DataFrame([{'question': q['question'], 'choice_index': q['choice_index'],
                       'numeric_rows': list(q['fields'].values())[:9]} for q in questions]))
print('PDF SHA-256:', hashlib.sha256(pdf.read_bytes()).hexdigest())
'''), code(r'''
manifest_rows, recording_rows = [], []
for folder in FOLDERS:
    mouse = int(folder.name)
    hashes = []
    for name in ['lfp_1.npy', 'lfp_2.npy', 'lfp_3.npy', 'spikes.npy', 'clusters.npy',
                 'brain_area.npy', 'waveforms.npy', 'trial_data.csv']:
        path = folder / name
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest_rows.append({'mouse': mouse, 'name': name, 'path': str(path),
                              'bytes': path.stat().st_size, 'sha256': digest})
        if name.startswith('lfp_'):
            hashes.append(digest)
    recording_rows.append({'mouse': mouse, 'folder': str(folder), 'lfp_identity': ':'.join(hashes)})
    print('Hashed mouse', mouse, flush=True)
manifest = pd.DataFrame(manifest_rows)
recordings = pd.DataFrame(recording_rows)
recordings['duplicate_lfp'] = recordings.lfp_identity.duplicated(keep=False)
display(recordings.drop(columns='lfp_identity'))
historical = json.loads((ROOT / 'q15_results' / 'provenance.json').read_text())['inputs']
old = pd.DataFrame(historical).rename(columns={'sha256': 'historical_sha256', 'bytes': 'historical_bytes'})
comparison = manifest.merge(old[['mouse', 'name', 'historical_sha256', 'historical_bytes']], on=['mouse', 'name'], how='inner')
comparison['matches_historical'] = comparison.sha256.eq(comparison.historical_sha256)
display(comparison[['mouse','name','bytes','historical_bytes','matches_historical']])
print('Changed original inputs:')
display(comparison.loc[~comparison.matches_historical])
OUT = ROOT / 'final' / 'results' / 'input_audit'
OUT.mkdir(parents=True, exist_ok=True)
manifest.to_csv(OUT / 'current_input_manifest.csv', index=False)
recordings.to_csv(OUT / 'current_recordings.csv', index=False)
comparison.to_csv(OUT / 'historical_input_comparison.csv', index=False)
pd.DataFrame(form_rows).to_csv(OUT / 'pdf_form_fields.csv', index=False)
(ROOT / 'final' / 'questionnaire_reference.json').write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding='utf-8')
'''), md("The following cell is run again after Q1–Q15 finish. It collects their independently computed comparisons; it does not change their answers."), code(r'''
answer_rows, numeric_rows = [], []
for question in range(1,16):
    out = ROOT / 'final' / 'results' / f'Q{question}'
    if (out / 'answer.json').exists():
        answer_rows.append(json.loads((out / 'answer.json').read_text()))
        numeric = pd.read_csv(out / 'questionnaire_comparison.csv')
        numeric.insert(0, 'question', question)
        numeric_rows.append(numeric)
verification = pd.DataFrame(answer_rows)
if len(verification):
    display(verification[['question', 'questionnaire_choice', 'computed_choice', 'choice_matches',
                           'numeric_fields_matching', 'numeric_fields_total', 'n_mice', 'method_audit']])
    verification.to_csv(ROOT / 'final' / 'results' / 'verification_summary.csv', index=False)
if numeric_rows:
    all_numeric = pd.concat(numeric_rows, ignore_index=True)
    display(all_numeric.loc[~all_numeric.matches_printed_precision])
    all_numeric.to_csv(ROOT / 'final' / 'results' / 'verification_numeric_fields.csv', index=False)
print('Scientific questions completed:', len(answer_rows), '/ 15')
historical_rows=[]
for question in [5,6,15]:
    path=ROOT/'final/results'/f'Q{question}'/'historical_inputs'/'answer.json'
    if path.exists():
        historical_rows.append(json.loads(path.read_text()))
if historical_rows:
    print('Separately labeled historical-cohort comparisons:')
    display(pd.DataFrame(historical_rows)[['question','n_mice','computed_choice','choice_matches','numeric_fields_matching','numeric_fields_total']])
    pd.DataFrame(historical_rows).to_csv(ROOT/'final/results/historical_verification_summary.csv',index=False)
''')]

cells = [md("""
# Q5. Undirected functional connectivity

Compute magnitude-squared coherence between spatial-median regional LFPs, using complete recordings, 4-s Hann windows, 50% overlap and constant detrending. Summarize uniformly over frequency bins in [1,80) Hz excluding 49–51 Hz. Exact duplicate three-area LFPs are excluded as a group, detected from current raw inputs. Bootstrap complete mice 100,000 times (seed 505); use null-centered bootstrap-t tests with Holm correction. Coherence measures undirected association and can reflect common input or reference effects.
"""), setup(5, 505, 100000, "bootstrap", units="magnitude-squared coherence"), code(r'''
from scipy.signal import coherence
spectra, score_rows, identities = [], [], []
for folder in FOLDERS:
    mouse = int(folder.name)
    traces, hashes = [], []
    for area in AREAS:
        path = folder / f'lfp_{area}.npy'
        with path.open('rb') as stream:
            hashes.append(hashlib.file_digest(stream, 'sha256').hexdigest())
        raw = np.load(path, mmap_mode='r')
        trace = np.empty(raw.shape[-1], float)
        for start in range(0, len(trace), 32768):
            block = np.asarray(raw[..., start:start+32768], float)
            assert np.isfinite(block).all()
            trace[start:start+len(block.T)] = np.median(block, axis=0) if raw.ndim == 2 else block
        traces.append(trace)
    assert len(set(map(len, traces))) == 1
    identities.append({'mouse': mouse, 'identity': ':'.join(hashes)})
    for first, second in combinations(range(3), 2):
        f, c = coherence(traces[first], traces[second], fs=FS, window='hann',
                          nperseg=2000, noverlap=1000, nfft=2000, detrend='constant')
        keep = (f >= 1.) & (f < 80.) & (abs(f-50.) > 1.)
        pair = f'{first+1}-{second+1}'
        score_rows.append({'mouse': mouse, 'pair': pair, 'coherence': c[keep].mean()})
        spectra.append({'mouse': mouse, 'pair': pair, 'frequency': f, 'coherence': c})
    print('Mouse', mouse, 'complete', flush=True)
identities = pd.DataFrame(identities)
duplicates = identities.loc[identities.identity.duplicated(keep=False), 'mouse'].tolist()
print('Excluded duplicate LFP mice:', duplicates)
scores = pd.DataFrame(score_rows)
wide = scores.loc[~scores.mouse.isin(duplicates)].pivot(index='mouse', columns='pair', values='coherence').reindex(columns=['1-2','1-3','2-3']).dropna().sort_index()
'''), code(STATS), code(ANSWER), code(PLOT), code(r'''
fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
for pair in ['1-2', '1-3', '2-3']:
    curves = [s['coherence'] for s in spectra if s['pair'] == pair and s['mouse'] not in duplicates]
    ax.plot(f, np.mean(curves, axis=0), label=pair)
ax.axvspan(49,51,color='0.9')
ax.set(xlim=(1,80), ylim=(0,1), xlabel='Frequency (Hz)', ylabel='Coherence')
ax.legend(title='Area pair')
plt.show()
''')]
finish(5, cells, "The PDF quotes a 16-mouse analysis excluding the former exact LFP duplicate pair 11/12. The current dataset is checked anew; a changed mouse-12 LFP can alter both the cohort and the confidence intervals. The PDF's claim that no broadband differences are significant must be checked against all three contrasts, separately from whether a unique strongest pair is supported.")

cells = [md("""
# Q8. Within-area 4–10 Hz spike–LFP phase locking

Median LFP across channels, fourth-order Butterworth bandpass applied forward/backward, Hilbert phase, and linear interpolation of unwrapped phase at spike times. Exclude 2 s at both edges and retain neurons with ≥50 retained spikes. PPC = (|Σ exp(iφ)|²−N)/(N(N−1)); average neurons within area/mouse, then mice equally. Use 10,000 paired mouse bootstrap intervals (seed 42) and exact paired sign-flip tests with Holm correction. Clock bounds are checked; no spike offsets are invented.
"""), setup(8, 42, units="PPC (dimensionless)"), code(r'''
from scipy.signal import butter, sosfiltfilt, hilbert
sos = butter(4, (4.,10.), btype='bandpass', fs=FS, output='sos')
unit_rows, qc_rows = [], []
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(), '    ') + r'''
    raw_arrays = [np.load(folder / f'lfp_{area}.npy', mmap_mode='r') for area in AREAS]
    lengths = [x.shape[-1] for x in raw_arrays]
    duration = min(lengths) / FS
    if len(set(lengths)) != 1 or times.min() < 0 or times.max() >= duration:
        qc_rows.append({'mouse': mouse, 'status': 'excluded_timing', 'spike_max': times.max(), 'lfp_stop': duration})
        continue
    local = []
    for area, raw in zip(AREAS, raw_arrays):
        trace = np.median(raw, axis=0) if raw.ndim == 2 else np.asarray(raw, float)
        assert np.isfinite(trace).all() and np.std(trace) > 0
        phase = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, trace))))
        for cid, a, train in zip(ids, areas, trains):
            if a != area:
                continue
            train = train[(train >= 2.) & (train < duration-2.)]
            position = train * FS
            left = np.floor(position).astype(int)
            fraction = position-left
            phi = phase[left]*(1-fraction) + phase[left+1]*fraction
            n_spikes = len(phi)
            z = np.exp(1j*phi).sum()
            ppc = (abs(z)**2-n_spikes)/(n_spikes*(n_spikes-1)) if n_spikes > 1 else np.nan
            local.append({'mouse': str(mouse), 'area': area, 'cluster_id': cid, 'n_spikes': n_spikes, 'ppc': ppc})
    unit_rows.extend(local)
    qc_rows.append({'mouse': mouse, 'status': 'ok', 'spike_max': times.max(), 'lfp_stop': duration})
    print('Mouse', mouse, 'complete', flush=True)
units = pd.DataFrame(unit_rows)
display(pd.DataFrame(qc_rows))
wide = units.loc[units.n_spikes >= 50].groupby(['mouse','area']).ppc.mean().unstack().reindex(columns=AREAS).dropna().sort_index()
'''), code(STATS), code(ANSWER), code(PLOT)]
finish(8, cells, "The PDF says bootstrap with Holm correction; the source implementation actually uses exact paired sign-flip p values and bootstrap CIs. Timing exclusions are recomputed from current arrays, not hard-coded to mice 2/12.")

cells = [md("""
# Q9. Relative excitation proxy: signed 30–50 Hz spectral slope

Welch PSD for every finite nonconstant channel (4-s Hann windows, 50% overlap, constant detrending). Fit log10 PSD = intercept + β log10 frequency over **30–50 Hz inclusive**, using Tukey-bisquare robust regression (c=4.685), tolerance 1e−8, maximum 200 iterations. No line-noise bins are removed. Exclude nonconverged fits; average accepted channel β within mouse/area, then give mice equal weight. Use 100,000 paired null-centered bootstrap-t draws (seed 9), with Holm correction. Higher signed β is the putative relative-excitation direction. This spectral proxy does not measure synaptic E/I directly.
"""), setup(9, 9, 100000, "bootstrap", units="signed beta (dimensionless)"), code(r'''
CI_SEED = 10  # original analysis used independent test and CI resamples
from scipy.signal import welch
import statsmodels.api as sm
fit_rows, example_fits = [], []
for folder in FOLDERS:
    mouse = int(folder.name)
    for area in AREAS:
        raw = np.load(folder / f'lfp_{area}.npy', mmap_mode='r')
        if raw.ndim == 1:
            raw = raw[None, :]
        for channel in range(len(raw)):
            x = np.asarray(raw[channel], float)
            if len(x) < 16*FS or not np.isfinite(x).all() or np.ptp(x) == 0:
                fit_rows.append({'mouse':mouse,'area':area,'channel':channel,'status':'invalid_channel','beta':np.nan})
                continue
            f, psd = welch(x, fs=FS, window='hann', nperseg=2000, noverlap=1000,
                            detrend='constant', scaling='density', average='mean')
            use = (f >= 30) & (f <= 50) & np.isfinite(psd) & (psd > 0)
            design = sm.add_constant(np.log10(f[use]), has_constant='add')
            y = np.log10(psd[use])
            ols = np.linalg.lstsq(design,y,rcond=None)[0]
            if np.max(np.abs(y-design@ols)) < 1e-12:
                params, converged, iterations = ols, True, 0
            else:
                result = sm.RLM(y, design, M=sm.robust.norms.TukeyBiweight(c=4.685)).fit(maxiter=200,tol=1e-8,conv='coefs')
                history = result.fit_history['params']
                converged = len(history)>=3 and np.all(np.abs(np.asarray(history[-1])-np.asarray(history[-2])) <= 1e-8)
                params, iterations = result.params, result.fit_history['iteration']
            status = 'ok' if converged else 'fit_not_converged'
            fit_rows.append({'mouse':mouse,'area':area,'channel':channel,'status':status,
                             'beta':params[1], 'beta_ols':ols[1], 'iterations':iterations})
            if mouse == 1 and channel == 0:
                example_fits.append({'area':area,'frequency':f[use],'psd':psd[use], 'fitted':10**(design@params)})
    print('Mouse', mouse, 'complete', flush=True)
fits = pd.DataFrame(fit_rows)
print('Channel fit statuses:', fits.status.value_counts().to_dict())
wide = fits.loc[fits.status == 'ok'].groupby(['mouse','area']).beta.mean().unstack().reindex(columns=AREAS).dropna().sort_index()
display(wide)
'''), code(STATS), code(ANSWER), code(PLOT), code(r'''
fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
for entry in example_fits:
    line, = ax.loglog(entry['frequency'],entry['psd'],'.',label=f"Area {entry['area']}")
    ax.loglog(entry['frequency'],entry['fitted'],color=line.get_color())
ax.set(xlabel='Frequency (Hz)',ylabel='PSD (input units²/Hz)',title='Mouse 1, channel 0: measured PSD and robust fit')
ax.legend()
plt.show()
''')]
finish(9, cells, "Signed beta and the original robust-regression settings reproduce the stated proxy, not the earlier 30–100 Hz exponent analysis. Accepted-channel counts are recomputed. A spectral slope ranking is conditional evidence, not a validated biological E/I ratio.")

DECODER = r'''
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
PHASES = ['foreperiod', 'stimulus_to_outcome', 'outcome_to_end']
score_rows, prediction_rows, selection_rows, quality_rows = [], [], [], []
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(), '    ') + '\n' + textwrap.indent(TRIAL_QC.strip(), '    ') + r'''
    label_name = 'variable_A' if QUESTION == 11 else 'variable_C'
    allowed = [0, 1] if QUESTION == 11 else [0, 2]
    invalid = ~trials[label_name].isin(allowed).to_numpy()
    status[(status == 'ok') & invalid] = 'outside_binary_labels'
    quality_rows.extend({'mouse': mouse, 'trial_row': i, 'status': s,
                         'label': trials[label_name].iloc[i]} for i,s in enumerate(status))
    rows = np.flatnonzero(status == 'ok')
    rows = rows[np.argsort(events[rows,0],kind='stable')]
    kept_events = events[rows]
    y = trials[label_name].to_numpy(int)[rows]
    if QUESTION == 12:
        y = (y == 2).astype(int)
    assert len(y) >= 100 and len(np.unique(y)) == 2
    # Each phase contributes four half-open bins with exact, variable durations.
    phase_arrays = []
    for phase in range(3):
        left, right = kept_events[:,phase], kept_events[:,phase+1]
        edges = left[:,None] + (right-left)[:,None] * np.linspace(0,1,5)
        edges[:,-1] = right
        counts = np.stack([np.diff(np.searchsorted(train, edges, side='left'),axis=1) for train in trains],axis=-1)
        phase_arrays.append(np.sqrt(counts / ((right-left)/4)[:,None,None]))
    if QUESTION == 11:
        nmatch = min(np.count_nonzero(areas == a) for a in AREAS)
        jobs = []
        for area in AREAS:
            available = np.flatnonzero(areas == area)
            for repeat in range(5):
                rng = np.random.default_rng(SEED + mouse*1000 + area*100 + repeat)
                chosen = np.sort(rng.choice(available,nmatch,replace=False))
                jobs.append((area,repeat,chosen))
    else:
        jobs = [(0,0,np.arange(len(ids)))]
    for area, repeat, chosen in jobs:
        features = {name: array[:,:,chosen].reshape(len(y),-1) for name,array in zip(PHASES,phase_arrays)}
        if QUESTION == 11:
            features['all_phases'] = np.concatenate(list(features.values()),axis=1)
        names = list(features)
        predictions = {name: np.full(len(y),np.nan) for name in names + ['nested_selected']}
        fold_ids = np.full(len(y),-1)
        positions = np.arange(len(y))
        for fold, test in enumerate(np.array_split(positions,5)):
            lo, hi = max(0,test[0]-1), min(len(y),test[-1]+2)
            train = positions[(positions < lo) | (positions >= hi)]
            inner_positions = np.arange(len(train))
            inner_scores = []
            for name in names:
                x = features[name]
                inner_predictions = np.full(len(train),np.nan)
                fit_jobs = [('outer',train,test)]
                for itest in np.array_split(inner_positions,3):
                    ilo, ihi = max(0,itest[0]-1), min(len(train),itest[-1]+2)
                    itrain = inner_positions[(inner_positions < ilo) | (inner_positions >= ihi)]
                    fit_jobs.append((itest, train[itrain], train[itest]))
                for local_test, fit_train, fit_test in fit_jobs:
                    assert len(np.unique(y[fit_train])) == 2
                    keep = np.ones(x.shape[1],bool) if QUESTION == 11 else np.ptp(x[fit_train],axis=0) > 0
                    if not keep.any():
                        predicted = np.zeros(len(fit_test))
                    else:
                        model = make_pipeline(StandardScaler(),LogisticRegression(
                            C=.1,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=SEED))
                        model.fit(x[fit_train][:,keep],y[fit_train])
                        predicted = model.predict_proba(x[fit_test][:,keep])[:,1] if QUESTION == 11 else model.decision_function(x[fit_test][:,keep])
                    if isinstance(local_test,str):
                        predictions[name][test] = predicted
                    else:
                        inner_predictions[local_test] = predicted
                threshold = .5 if QUESTION == 11 else 0.
                inner_scores.append(balanced_accuracy_score(y[train],inner_predictions >= threshold))
            best = int(np.argmax(inner_scores))
            predictions['nested_selected'][test] = predictions[names[best]][test]
            fold_ids[test] = fold
            selection_rows.append({'mouse':mouse,'area':area,'repeat':repeat,'fold':fold,
                                    'selected':names[best],'inner_accuracy':inner_scores[best]})
        for name, predicted in predictions.items():
            assert np.isfinite(predicted).all()
            score_rows.append({'mouse':mouse,'area':area,'repeat':repeat,'representation':name,
                               'balanced_accuracy':balanced_accuracy_score(y,predicted >= threshold),
                               'roc_auc':roc_auc_score(y,predicted),'n_trials':len(y),'n_units':len(chosen)})
        prediction_rows.extend({'mouse':mouse,'area':area,'repeat':repeat,'trial_row':int(r),
                                 'fold':int(f),'label':int(label),'prediction':float(pred)}
                                for r,f,label,pred in zip(rows,fold_ids,y,predictions['nested_selected']))
    print('Mouse',mouse,':',len(y),'retained trials;',len(jobs),'neuron subsets',flush=True)
repeat_scores = pd.DataFrame(score_rows)
quality = pd.DataFrame(quality_rows)
display(quality.groupby('status').size().rename('trial_rows').to_frame())
per_mouse = repeat_scores.groupby(['mouse','area','representation'],as_index=False).balanced_accuracy.mean()
if QUESTION == 11:
    primary = per_mouse.loc[per_mouse.representation == 'nested_selected']
    wide = 100 * primary.pivot(index='mouse',columns='area',values='balanced_accuracy').reindex(columns=AREAS).sort_index()
else:
    primary = per_mouse.loc[per_mouse.representation.isin(PHASES)]
    wide = 100 * primary.pivot(index='mouse',columns='representation',values='balanced_accuracy').reindex(columns=PHASES).sort_index()
display(wide)
OUT.mkdir(parents=True,exist_ok=True)
repeat_scores.to_csv(OUT / 'repeat_decoding_scores.csv',index=False)
pd.DataFrame(prediction_rows).to_csv(OUT / 'held_out_predictions.csv',index=False)
pd.DataFrame(selection_rows).to_csv(OUT / 'training_selections.csv',index=False)
quality.to_csv(OUT / 'trial_quality.csv',index=False)
'''

for q in [11,12]:
    intro = """
# Q11. Information about variable A, excluding intertrial intervals

Represent each trial phase with four square-root firing-rate bins. Match neuron counts to each mouse's smallest area population and average five seeded subsets per area. A class-balanced logistic regression (C=0.1, liblinear) uses training-only standardization. Five chronological outer test blocks each purge one adjacent retained trial from training; three inner chronological folds choose among the three phases and their concatenation. Pool outer held-out predictions within mouse before calculating balanced accuracy, then average subset scores and mice. This evaluates decoding, not total Shannon information.
""" if q==11 else """
# Q12. Trial segment with the best decoding of variable C

Compare the three full trial phases using C=0 versus C=2; C=1 is outside this binary analysis. Use all recorded neurons, four square-root firing-rate bins per phase, training-only standardization and balanced logistic regression (C=0.1, liblinear). Five chronological outer test blocks purge adjacent training trials. Three inner folds choose a phase independently of outer test labels. Compare the three fixed-phase outer scores; the nested-selected score is also retained.

Timing QC is independent of decoding scores. All original C=1 trials are described by the QC table, including their duration-cap exclusion. Results concern full phases of unequal lengths; a first-50-ms analysis can have a different descriptive leader and is a different estimand.
"""
    cells=[md(intro),setup(q,q,units="% balanced accuracy (chance = 50%)"),md("Load spikes, reject invalid trials, build features, and evaluate the nested decoder. Every fit and split is explicit below."),code(DECODER),md("Compare mice, with 10,000 paired percentile-bootstrap intervals and exact sign-flip tests, Holm-corrected over three contrasts."),code(STATS),code(ANSWER),code(PLOT)]
    finish(q,cells,"The reported accuracy is balanced accuracy. A maximum mean does not establish a uniquely best area/phase. Temporal selection uses only training data; uncertainty is over mice, conditional on the fitted decoding procedure.")

cells=[md("""
# Q13. Neural dimensionality during stimulus to outcome

Timing-valid trials, every phase ≤30 s and stimulus-to-outcome duration ≥100 ms; no behavioral-label or firing-rate selection. Count spikes in complete 20-ms bins inside [stim_start,outcome), discard incomplete tails. Each trial has total covariance weight 1/T. Draw 100 five-neuron subsets per mouse/area with SeedSequence([13,mouse,area,5]); five is the largest common population size. PR = tr(C)² / Σ Cᵢⱼ². Average subsets before inference; neurons, trials, bins and subsets do not add independent mice.

This estimates observed linear covariance dimensionality for five recorded neurons. It includes spike noise and task-locked responses and does not extrapolate to an entire brain area. Bootstrap 10,000 complete mice (seed 13); use exact paired sign-flip tests and Holm correction.
"""),setup(13,13,units="participation ratio (dimensionless)"),code(r'''
scores, qc_rows, subset_rows = [], [], []
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(),'    ') + '\n' + textwrap.indent(TRIAL_QC.strip(),'    ') + r'''
    too_short = (events[:,2]-events[:,1]) < .1
    status[(status == 'ok') & too_short] = 'stimulus_to_outcome_below_100ms'
    qc_rows.extend({'mouse':mouse,'trial_row':i,'status':s} for i,s in enumerate(status))
    intervals = events[status == 'ok',1:3]
    bins_per_trial = np.floor((intervals[:,1]-intervals[:,0])/.020 + 1e-9).astype(int)
    edges = [np.minimum(a+np.arange(k+1)*.020,b) for (a,b),k in zip(intervals,bins_per_trial)]
    left = np.concatenate([e[:-1] for e in edges])
    right = np.concatenate([e[1:] for e in edges])
    x = np.column_stack([np.searchsorted(train,right,side='left')-np.searchsorted(train,left,side='left') for train in trains]).astype(float)
    trial_index = np.repeat(np.arange(len(intervals)),bins_per_trial)
    weights = 1/bins_per_trial[trial_index]/len(intervals)
    assert np.isclose(weights.sum(),1)
    z = x - weights @ x
    covariance = (z.T * weights) @ z
    assert min(np.count_nonzero(areas==a) for a in AREAS) >= 5
    for area in AREAS:
        available = np.flatnonzero(areas==area)
        rng = np.random.default_rng(np.random.SeedSequence([13,mouse,area,5]))
        for repeat in range(100):
            chosen = rng.choice(available,5,replace=False)
            c = covariance[np.ix_(chosen,chosen)]
            pr = np.trace(c)**2/np.sum(c*c) if np.sum(c*c)>0 else np.nan
            assert not np.isfinite(pr) or 1-1e-9 <= pr <= 5+1e-9
            scores.append({'mouse':mouse,'area':area,'repeat':repeat,'pr':pr})
            subset_rows.append({'mouse':mouse,'area':area,'repeat':repeat,'cluster_ids':ids[chosen].tolist()})
    print('Mouse',mouse,':',len(intervals),'trials,',len(x),'bins',flush=True)
scores = pd.DataFrame(scores)
quality = pd.DataFrame(qc_rows)
display(quality.groupby('status').size().rename('trial_rows').to_frame())
wide = scores.groupby(['mouse','area']).pr.mean().unstack().reindex(columns=AREAS).sort_index()
display(wide)
'''),code(STATS),code(ANSWER),code(PLOT)]
finish(13,cells,"Recomputes the questionnaire's primary five-neuron, equal-trial-weighted PR analysis. Larger-population analyses answer a different population-size question and are not substituted for the printed five-neuron values.")

cells=[md("""
# Q14. Lowest modularity over the entire recording

Build positive-weight STTC networks for ±5/10/20/50/100 ms half-windows. Bounds use the LFP extent; if spikes exceed it, retain them by explicitly extending to the observed spike span and flag the estimated bounds. Negative edges become zero; diagonal edges are removed. Optimize weighted Louvain modularity at resolution 1 over seeds 14–23 and retain the largest Q. Use all active neurons. The questionnaire table reports the 5-ms condition.

At each window, average independent mice equally and bootstrap them 10,000 times (seed 14). Exact paired sign-flip p values are Holm-corrected across **all 15 contrasts across five windows**. Optimized Q alone is not a test for community structure beyond chance; neuron sampling, graph choices and timescale affect it.
"""),setup(14,14,units="Louvain modularity Q (dimensionless)",lower=True),code(r'''
import networkx as nx
DTS = np.array([.005,.010,.020,.050,.100])
network_rows, bounds_rows = [], []
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(),'    ') + r'''
    lengths = [np.load(folder/f'lfp_{a}.npy',mmap_mode='r').shape[-1] for a in AREAS]
    assert len(set(lengths)) == 1
    start, stop = 0., lengths[0]/FS
    estimated = times.min()<start or times.max()>=stop
    if estimated:
        start, stop = min(start,times.min()), max(stop,np.nextafter(times.max(),np.inf))
    bounds_rows.append({'mouse':mouse,'start':start,'stop':stop,'estimated_bounds':estimated})
    for area in AREAS:
        active = [train[(train>=start)&(train<stop)] for a,train in zip(areas,trains) if a==area and len(train)]
        tile_rows = []
        for train in active:
            coverage = []
            for dt in DTS:
                left,right = np.maximum(train-dt,start),np.minimum(train+dt,stop)
                previous = np.r_[start,right[:-1]]
                coverage.append(np.maximum(0,right-np.maximum(left,previous)).sum()/(stop-start))
            tile_rows.append(coverage)
        tiles = np.asarray(tile_rows)
        matrices = np.repeat(np.eye(len(active))[None,:,:],len(DTS),axis=0)
        for i,j in combinations(range(len(active)),2):
            proportions = []
            for a,b in [(active[i],active[j]),(active[j],active[i])]:
                ix = np.searchsorted(b,a)
                distance = np.minimum(abs(a-b[np.clip(ix,0,len(b)-1)]),abs(a-b[np.clip(ix-1,0,len(b)-1)]))
                proportions.append((distance[:,None]<=DTS).mean(axis=0))
            p = np.asarray(proportions)
            t = np.stack([tiles[j],tiles[i]])
            denom = 1-p*t
            terms = np.divide(p-t,denom,out=np.ones_like(p),where=denom!=0)
            matrices[:,i,j] = matrices[:,j,i] = terms.mean(axis=0)
        for dt,matrix in zip(DTS,matrices):
            adjacency = np.maximum(matrix,0)
            np.fill_diagonal(adjacency,0)
            graph = nx.from_numpy_array(adjacency)
            candidates = []
            for seed in range(14,24):
                communities = nx.community.louvain_communities(graph,weight='weight',resolution=1.,seed=seed)
                q = nx.community.modularity(graph,communities,weight='weight',resolution=1.)
                candidates.append(q)
            network_rows.append({'mouse':mouse,'area':area,'dt_ms':round(dt*1000),
                                  'q':max(candidates),'optimizer_sd':np.std(candidates),'n_neurons':len(active)})
    print('Mouse',mouse,'network optimization complete',flush=True)
networks = pd.DataFrame(network_rows)
display(pd.DataFrame(bounds_rows))
display(networks.groupby(['dt_ms','area']).q.mean().unstack())
'''),code(r'''
all_summaries, all_tests = [], []
for dt in [5,10,20,50,100]:
    wide = networks.loc[networks.dt_ms==dt].pivot(index='mouse',columns='area',values='q').reindex(columns=AREAS).dropna().sort_index()
''' + textwrap.indent(STATS.strip(),'    ') + r'''
    summary['dt_ms'] = dt
    tests['dt_ms'] = dt
    all_summaries.append(summary)
    all_tests.append(tests)
all_summaries,all_tests = pd.concat(all_summaries,ignore_index=True),pd.concat(all_tests,ignore_index=True)
p = all_tests.p.to_numpy()
rank = np.argsort(p)
adjusted = np.empty(len(p))
adjusted[rank] = np.minimum(1,np.maximum.accumulate(p[rank]*np.arange(len(p),0,-1)))
all_tests['p_holm'] = adjusted
all_tests['reject_holm'] = adjusted < .05
display(all_tests)
summary = all_summaries.loc[all_summaries.dt_ms==5].copy()
tests = all_tests.loc[all_tests.dt_ms==5].copy()
wide = networks.loc[networks.dt_ms==5].pivot(index='mouse',columns='area',values='q').reindex(columns=AREAS).sort_index()
values = wide.to_numpy()
OUT.mkdir(parents=True,exist_ok=True)
all_summaries.to_csv(OUT/'all_windows_estimates.csv',index=False)
all_tests.to_csv(OUT/'all_windows_paired_tests.csv',index=False)
'''),code(ANSWER),code(PLOT)]
finish(14,cells,"The PDF's numeric table is the 5-ms all-neuron positive-weight condition. Its broader wording 'no differences' is stronger than the original result: the saved 100-ms comparison Area 1 < Area 3 passed the 15-test Holm correction. A timescale-independent lowest area was not established.")

cells=[md("""
# Q3. Ripple density: candidates versus confirmed SWRs

Follow the two detector recipes in the questionnaire, excluding mice 2,14,15 as specified there. Process consecutive groups of up to ten channels separately over the complete recording. A 500-Hz sampling clock leaves only 2.22–5 samples per cycle in the 100–225 Hz band; morphology must be interpreted cautiously.

Detector 1: second-order Butterworth 100–225 Hz, forward/backward; Hilbert amplitude, 15-ms fourth-order Savitzky–Golay and 2.3/6.7-ms moving averages; strict envelope >2×sample-SD boundaries, peaks >2/3/4/5/10×SD, and merge gaps strictly below 15 ms. No mean subtraction.

Detector 2: Q(t)=Σ(channel−instantaneous group mean)² on raw channels; bandpass Q itself with the same second-order 100–225 Hz filter, retaining signed values. A positive upward crossing ≥1e−8 qualifies if ≥4 positive local maxima at least 1e−8 occur in [onset,onset+50 ms). Only complete windows qualify; merge overlapping qualifying windows, keeping touching windows separate.

Neither recipe validates physiological SWRs or rejects all artifacts. Counts below are **candidates per group**, with no cross-channel deduplication. The questionnaire reports no confirmed SWR density (n.a.). The code can reproduce the candidate search and display examples; it cannot independently verify the questionnaire author's visual judgment.
"""),setup(3,3,units="confirmed SWRs/min"),code(r'''
from scipy.signal import butter, sosfiltfilt, hilbert, savgol_filter, find_peaks
EXCLUDE = {2,14,15}
sos = butter(2,(100.,225.),btype='bandpass',fs=FS,output='sos')
count_rows, examples = [], []
for folder in FOLDERS:
    mouse = int(folder.name)
    if mouse in EXCLUDE:
        continue
    for area in AREAS:
        raw = np.load(folder/f'lfp_{area}.npy',mmap_mode='r')
        if raw.ndim==1:
            raw=raw[None,:]
        for group_start in range(0,len(raw),10):
            channels = np.asarray(raw[group_start:group_start+10],float)
            average = channels.mean(axis=0)
            filtered = sosfiltfilt(sos,average)
            envelope = savgol_filter(abs(hilbert(filtered)),9,polyorder=4)
            for window_ms in [2.3,6.7]:
                width = max(1,int(np.floor(window_ms*FS/1000+.5)))
                ix = np.arange(len(envelope))
                left,right = np.maximum(0,ix-width//2),np.minimum(len(envelope),ix+(width-1)//2+1)
                cumulative = np.r_[0.,np.cumsum(envelope)]
                envelope = (cumulative[right]-cumulative[left])/(right-left)
            sd = envelope.std(ddof=1)
            edge = np.diff(np.r_[False,envelope>2*sd,False].astype(np.int8))
            starts,stops = np.flatnonzero(edge==1),np.flatnonzero(edge==-1)
            peaks = np.array([a+np.argmax(envelope[a:b]) for a,b in zip(starts,stops)],int)
            peak_sd = envelope[peaks]/sd
            for threshold in [2,3,4,5,10]:
                passing = peak_sd > threshold
                merged = []
                for a,b in zip(starts[passing],stops[passing]):
                    if merged and (a-merged[-1][1])/FS < .015:
                        merged[-1][1]=b
                    else:
                        merged.append([a,b])
                count_rows.append({'mouse':mouse,'area':area,'group_start':group_start,
                                   'detector':f'envelope_{threshold}sd','count':len(merged),
                                   'duration_min':len(average)/FS/60,'channels':len(channels)})
            q = np.sum((channels-average)**2,axis=0)
            filtered_q = sosfiltfilt(sos,q)
            qpeaks,_ = find_peaks(filtered_q,height=1e-8)
            above=filtered_q>=1e-8
            onsets=np.flatnonzero(above & ~np.r_[False,above[:-1]])
            ends=onsets+25
            npeaks=np.searchsorted(qpeaks,ends,side='left')-np.searchsorted(qpeaks,onsets,side='left')
            passed=(ends<=len(q))&(npeaks>=4)
            merged=[]
            for a,b in zip(onsets[passed],ends[passed]):
                if merged and a<merged[-1][1]:
                    merged[-1][1]=max(merged[-1][1],b)
                else:
                    merged.append([a,b])
            count_rows.append({'mouse':mouse,'area':area,'group_start':group_start,
                               'detector':'filtered_quadratic','count':len(merged),
                               'duration_min':len(average)/FS/60,'channels':len(channels)})
            if mouse==1 and group_start==0:
                center = int(peaks[np.argmax(peak_sd)]) if len(peaks) else int(np.argmax(envelope))
                left,right=max(0,center-250),min(len(q),center+250)
                examples.append({'area':area,'time':(np.arange(left,right)-center)/FS,
                                 'average':average[left:right],'filtered':filtered[left:right],
                                 'envelope':envelope[left:right],'filtered_q':filtered_q[left:right],
                                 'sd':sd})
    print('Mouse',mouse,'both detectors complete',flush=True)
counts=pd.DataFrame(count_rows)
counts['candidate_rate_per_min']=counts['count']/counts.duration_min
per_mouse=counts.groupby(['detector','mouse','area']).candidate_rate_per_min.mean().reset_index()
display(counts.groupby(['detector','area']).agg(candidates=('count','sum'),groups=('count','size')))
display(per_mouse.pivot(index=['detector','mouse'],columns='area',values='candidate_rate_per_min'))
OUT.mkdir(parents=True,exist_ok=True)
counts.to_csv(OUT/'candidate_group_counts.csv',index=False)
'''),code(r'''
fig,axes=plt.subplots(4,3,figsize=(13,9),sharex=True,constrained_layout=True)
for column,entry in enumerate(examples):
    for row,key in enumerate(['average','filtered','envelope','filtered_q']):
        axes[row,column].plot(entry['time'],entry[key],lw=.8)
    axes[0,column].set_title(f"Mouse 1, area {entry['area']}, first group")
    axes[2,column].axhline(2*entry['sd'],color='0.6',ls='--')
    axes[2,column].axhline(10*entry['sd'],color='r',ls='--')
    axes[3,column].axhline(1e-8,color='r',ls='--')
    axes[3,column].set_xlabel('Time from envelope candidate peak (s)')
for ax,label in zip(axes[:,0],['Raw mean LFP','Ripple band','Envelope','Signed filtered Q']):
    ax.set_ylabel(label)
plt.show()
summary=pd.DataFrame({'label':AREAS,'mean':np.nan,'ci_low':np.nan,'ci_high':np.nan,'n_mice':15})
tests=pd.DataFrame({'label_a':[1,1,2],'label_b':[2,3,3],'difference':np.nan,
                    'ci_low':np.nan,'ci_high':np.nan,'p':np.nan,'p_holm':np.nan,'reject_holm':False})
computed_choice=4
answer='Not enough evidence to assign confirmed physiological SWR density; detector candidates are reported separately.'
display(Markdown('**'+answer+'**'))
''')]
finish(3,cells,"The n.a. fields are preserved as unavailable physiological estimates, not converted into zero SWRs. Candidate counts cannot verify the author's visual assessment. Exclusions 2,14,15 follow the PDF; the nominal upper band is 225 Hz, below the 250-Hz Nyquist limit.")

cells=[md("""
# Q6. Directed functional connectivity: spikes to LFP

The questionnaire's numeric values correspond to **regional spikes→LFP** edges of a joint six-signal VAR, not LFP→LFP edges. For each area, combine LFP channels by the pointwise median and average into 10-ms bins; pool spikes into the same bins. In every complete nonoverlapping 60-s epoch, linearly detrend and standardize all six signals, then fit 10 lags (100 ms history). Conditional GC = log(restricted/full residual SSE). Compute source-exclusion Wald scores from the full design covariance, algebraically equivalent to restricted regressions.

Retain current, independent LFP inputs and report alignment failures. Each mouse contributes its median across fitted epochs. For comparison with the PDF, bootstrap these descriptive scores 100,000 times (test seed 6; CI seed 7), with Holm correction. Separately assess VAR stability, ADF p<0.05 for all inputs, and whiteness p≥0.05. A qualified mouse needs ≥10 passing epochs and ≥50% passing coverage. Bootstrap significance cannot repair failed model diagnostics. Directionality is predictive, not anatomical causation.
"""),setup(6,6,100000,'bootstrap',units="conditional GC (natural-log variance ratio)"),code(r'''
from scipy.signal import detrend
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
CI_SEED=7
OPTIONS=['1->2','3->2','3->1']
edge_rows,qc_rows,identity_rows=[],[],[]
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(),'    ') + r'''
    traces,hashes=[],[]
    for area in AREAS:
        path=folder/f'lfp_{area}.npy'
        with path.open('rb') as stream:
            hashes.append(hashlib.file_digest(stream,'sha256').hexdigest())
        raw=np.load(path,mmap_mode='r')
        trace=np.empty(raw.shape[-1],float)
        for start in range(0,len(trace),32768):
            block=raw[...,start:start+32768]
            trace[start:start+block.shape[-1]]=np.median(block,axis=0) if raw.ndim==2 else block
        traces.append(trace)
    identity_rows.append({'mouse':mouse,'identity':':'.join(hashes)})
    assert len(set(map(len,traces)))==1
    duration=len(traces[0])/FS
    if times.min()<0 or times.max()>=duration:
        qc_rows.append({'mouse':mouse,'epoch':-1,'qualified':False,'reason':'spike_lfp_bounds_mismatch'})
        print('Mouse',mouse,'excluded for spike/LFP bounds',flush=True)
        continue
    nbins=len(traces[0])//5
    lfp=np.column_stack([trace[:nbins*5].reshape(nbins,5).mean(axis=1) for trace in traces])
    counts=[]
    for area in AREAS:
        area_ids=ids[areas==area]
        area_times=times[np.isin(clusters,area_ids)]
        # Preserve the original sample-clock binning, including float boundaries.
        spike_bins=np.floor(area_times*FS/5).astype(int)
        counts.append(np.bincount(spike_bins[spike_bins<nbins],minlength=nbins))
    signals=np.column_stack([lfp,np.column_stack(counts)])
    for epoch in range(nbins//6000):
        x=signals[epoch*6000:(epoch+1)*6000]
        try:
            x=detrend(x,axis=0,type='linear')
            assert np.isfinite(x).all() and (x.std(axis=0)>1e-12).all()
            x=x/x.std(axis=0)
            model=VAR(x).fit(10,trend='c')
            stable=bool(model.is_stable())
            adf_p=[adfuller(x[:,j],maxlag=10,autolag=None,regression='c')[1] for j in range(6)]
            whiteness=float(model.test_whiteness(nlags=25,adjusted=True).pvalue)
            qualified=stable and max(adf_p)<.05 and whiteness>=.05
            design=np.column_stack([np.ones(len(x)-10)]+[x[10-lag:len(x)-lag] for lag in range(1,11)])
            assert np.linalg.matrix_rank(design)==design.shape[1]
            gram_inverse=np.linalg.inv(design.T@design)
            params=np.asarray(model.params)
            variance=np.diag(np.asarray(model.sigma_u))
            for source,target in [(0,1),(2,1),(2,0)]:
                ix=1+(source+3)+np.arange(10)*6
                beta=params[ix,target]
                covariance=gram_inverse[np.ix_(ix,ix)]*variance[target]
                wald=max(0.,float(beta@np.linalg.solve(covariance,beta)))
                gc=np.log1p(wald/model.df_resid)
                edge_rows.append({'mouse':mouse,'epoch':epoch,'direction':f'{source+1}->{target+1}',
                                  'gc':gc,'qualified':qualified})
            qc_rows.append({'mouse':mouse,'epoch':epoch,'qualified':qualified,'reason':'ok' if qualified else 'diagnostic_warning',
                            'stable':stable,'max_adf_p':max(adf_p),'whiteness_p':whiteness})
        except (ValueError,AssertionError,np.linalg.LinAlgError) as error:
            qc_rows.append({'mouse':mouse,'epoch':epoch,'qualified':False,'reason':str(error)})
    print('Mouse',mouse,':',nbins//6000,'complete epochs fitted',flush=True)
edges=pd.DataFrame(edge_rows)
quality=pd.DataFrame(qc_rows)
identities=pd.DataFrame(identity_rows)
duplicates=identities.loc[identities.identity.duplicated(keep=False),'mouse']
edges=edges.loc[~edges.mouse.isin(duplicates)]
wide=edges.groupby(['mouse','direction']).gc.median().unstack().reindex(columns=OPTIONS).dropna().sort_index()
display(quality.groupby(['mouse','reason']).size().rename('epochs').to_frame())
display(wide)
OUT.mkdir(parents=True,exist_ok=True)
edges.to_csv(OUT/'epoch_scores.csv',index=False)
quality.to_csv(OUT/'model_diagnostics.csv',index=False)
'''),code(STATS),code(ANSWER),code(PLOT),code(r'''
attempted=quality.loc[quality.epoch>=0].groupby('mouse').size()
passed=quality.loc[(quality.epoch>=0)&quality.qualified].groupby('mouse').size().reindex(attempted.index,fill_value=0)
qualified_mice=attempted.index[(passed>=10)&(passed/attempted>=.5)]
print('Qualified mice (>=10 and >=50% passing epochs):',qualified_mice.tolist())
display(pd.DataFrame({'attempted_epochs':attempted,'qualified_epochs':passed,'passing_fraction':passed/attempted}))
descriptive_choice=computed_choice
answer += ' These are exploratory fitted scores; a directional inference also requires adequate model diagnostics.'
if len(qualified_mice)<8:
    computed_choice=4
    answer += ' Fewer than eight mice pass the diagnostic coverage gate, so no validated strongest direction is established.'
display(Markdown('**'+answer+'**'))
''')]
finish(6,cells,"The PDF selects 3→1 using descriptive spikes→LFP scores, including diagnostic-warning fits. A scientifically qualified answer can be 'not enough data' despite significant fitted-score contrasts. Historical values used 15 mice after excluding duplicated LFPs 11/12 and a timing failure; current inputs/cohorts are audited anew. The printed CIs also differ slightly from the saved 100,000-resample CIs.")

# Vectorized exponential profile fitting, expressed only as linear statements.
PROFILE = r'''
fit_rows=[]
log_grid=np.linspace(np.log(5.),np.log(2000.),240)
e_grid=np.exp(-lags[None,:]/np.exp(log_grid)[:,None])
ec_grid=e_grid-e_grid.mean(axis=1,keepdims=True)
evar_grid=np.maximum((ec_grid**2).sum(axis=1),1e-30)
for batch_start in range(0,len(curves_to_fit),256):
    y=curves_to_fit[batch_start:batch_start+256]
    ym=y.mean(axis=1)
    centered=y-ym[:,None]
    sst=(centered**2).sum(axis=1)
    covariance=centered@ec_grid.T
    amplitudes=np.maximum(covariance/evar_grid[None,:],0)
    errors=sst[:,None]-2*amplitudes*covariance+amplitudes**2*evar_grid[None,:]
    best=errors.argmin(axis=1)
    left=log_grid[np.maximum(best-1,0)]
    right=log_grid[np.minimum(best+1,len(log_grid)-1)]
    # Refine each interior grid minimum without an optimizer callback.
    for refinement in range(50):
        candidates=np.stack([(2*left+right)/3,(left+2*right)/3],axis=1)
        e=np.exp(-lags[None,None,:]/np.exp(candidates)[:,:,None])
        ec=e-e.mean(axis=2,keepdims=True)
        ev=np.maximum((ec**2).sum(axis=2),1e-30)
        cov=(ec*centered[:,None,:]).sum(axis=2)
        a=np.maximum(cov/ev,0)
        c=ym[:,None]-a*e.mean(axis=2)
        error=((a[:,:,None]*e+c[:,:,None]-y[:,None,:])**2).sum(axis=2)
        first_better=error[:,0] <= error[:,1]
        right=np.where(first_better,candidates[:,1],right)
        left=np.where(first_better,left,candidates[:,0])
    log_tau=(left+right)/2
    log_tau=np.where(best==0,log_grid[0],np.where(best==len(log_grid)-1,log_grid[-1],log_tau))
    tau=np.exp(log_tau)
    e=np.exp(-lags[None,:]/tau[:,None])
    ec=e-e.mean(axis=1,keepdims=True)
    a=np.maximum((ec*centered).sum(axis=1)/np.maximum((ec**2).sum(axis=1),1e-30),0)
    c=ym-a*e.mean(axis=1)
    sse=((a[:,None]*e+c[:,None]-y)**2).sum(axis=1)
    r2=1-np.divide(sse,sst,out=np.full_like(sse,np.nan),where=sst>1e-16)
    for t,amplitude,offset,r in zip(tau,a,c,r2):
        reason='ok'
        if t<=5*1.01 or t>=2000*.99:
            reason='tau_boundary'
        elif amplitude<=1e-6:
            reason='nonpositive_amplitude'
        elif amplitude>2 or abs(offset)>1:
            reason='implausible_parameters'
        elif not np.isfinite(r) or r<.5:
            reason='poor_fit_R2'
        fit_rows.append({'tau_raw_ms':t,'tau_ms':t if reason=='ok' else np.nan,
                          'amplitude':amplitude,'offset':offset,'r2':r,'reason':reason,'accepted':reason=='ok'})
fit_results=pd.DataFrame(fit_rows)
'''

cells=[md("""
# Q10. Classical intrinsic neuronal timescale during baseline

For every mouse, retain valid nonoverlapping 0.5-s intervals immediately before stimulus onset, contained within the trial foreperiod and observed spike span. Count spikes in **fixed 25-ms bins**. Require ≥30 trials; neuron inclusion requires ≥50 baseline spikes, ≥1 Hz and nonzero across-trial variance in every bin.

For each neuron compute Pearson correlations **across trials** for each pair of time bins, then average pairs with the same lag (25,50,…,400 ms). Average neurons within mouse/area, then mice equally. Fit R(t)=A exp(−t/τ)+C, with A≥0, free C, τ∈[5,2000] ms. Profile A,C analytically on a log-τ grid and refine the minimum with explicit ternary-search steps; there is no custom fit function or callback.

Exclude decay fits with boundary τ, nonpositive A, A>2, |C|>1 or R²<0.5. Bootstrap 5,000 paired mouse curves (seed 10), refitting every draw, and require ≥80% accepted draws for a CI. Compare reliable areas by 9,999 whole-curve paired label swaps, including boundary fits in the permutation null; retain the full three-test Holm family. Missing Area 2 decay prevents establishing a shortest area across all three.
"""),setup(10,10,5000,units="tau (ms)",lower=True),code(r'''
acf_rows,unit_rows,trial_rows=[],[],[]
for folder in FOLDERS:
''' + textwrap.indent(LOAD_SPIKES.strip(),'    ') + r'''
    trials=pd.read_csv(folder/'trial_data.csv')
    events=trials[EVENTS].to_numpy(float)
    status=np.full(len(trials),'ok',dtype=object)
    baseline_start=events[:,1]-.5
    checks=[(~np.isfinite(events).all(axis=1),'nonfinite_event'),
            (~((events[:,0]<events[:,1])&(events[:,1]<=events[:,2])&(events[:,2]<events[:,3])),'invalid_event_order'),
            (trials.stim_start.duplicated().to_numpy(),'duplicate_stimulus'),
            (baseline_start<events[:,0]-1e-9,'short_foreperiod'),
            ((baseline_start<times.min())|(events[:,1]>times.max()),'outside_observed_spike_span')]
    for mask,reason in checks:
        status[(status=='ok')&mask]=reason
    previous=-np.inf
    for idx in np.argsort(baseline_start):
        if status[idx]=='ok':
            if baseline_start[idx]<previous-1e-9:
                status[idx]='overlapping_baseline'
            else:
                previous=events[idx,1]
    trial_rows.extend({'mouse':mouse,'trial_row':i,'status':s} for i,s in enumerate(status))
    starts=baseline_start[status=='ok']
    assert len(starts)>=30
    edges=starts[:,None]+np.arange(21)[None,:]*.025
    counts=np.stack([np.diff(np.searchsorted(train,edges,side='left'),axis=1) for train in trains],axis=2).astype(float)
    for area in AREAS:
        unit_mask=areas==area
        x=counts[:,:,unit_mask]
        total=x.sum(axis=(0,1))
        rate=total/(len(starts)*.5)
        eligible=(total>=50)&(rate>=1.)&(x.var(axis=0)>0).all(axis=0)
        unit_rows.extend({'mouse':mouse,'area':area,'cluster_id':int(cid),'eligible':bool(keep)}
                         for cid,keep in zip(ids[unit_mask],eligible))
        if not eligible.any():
            continue
        x=x[:,:,eligible]
        centered=x-x.mean(axis=0,keepdims=True)
        norms=np.sqrt((centered**2).sum(axis=0))
        z=centered/norms[None,:,:]
        for lag in range(1,17):
            correlations=np.sum(z[:,:-lag]*z[:,lag:],axis=0)
            acf_rows.append({'mouse':mouse,'area':area,'lag_ms':lag*25,'acf':correlations.mean()})
    print('Mouse',mouse,':',len(starts),'baseline trials',flush=True)
acf=pd.DataFrame(acf_rows)
display(pd.DataFrame(trial_rows).groupby('status').size().rename('trials').to_frame())
lags=np.arange(25.,401.,25.)
mouse_ids=np.sort(acf.mouse.unique())
matrices=[acf.loc[acf.area==area].pivot(index='mouse',columns='lag_ms',values='acf').reindex(index=mouse_ids,columns=lags).to_numpy() for area in AREAS]
values=np.stack(matrices,axis=1)
complete=np.isfinite(values).all(axis=(1,2))
print('Complete mice:',mouse_ids[complete].tolist())
values=values[complete]
n=len(values)
indices=np.random.default_rng(10).integers(0,n,size=(5000,n))
pooled=values.mean(axis=0)
boot_curves=values[indices].mean(axis=1)
curves_to_fit=np.concatenate([pooled,boot_curves.reshape(-1,len(lags))],axis=0)
'''),code(PROFILE),code(r'''
points=fit_results.iloc[:3].copy().reset_index(drop=True)
draws=fit_results.tau_ms.to_numpy()[3:].reshape(5000,3)
summary_rows=[]
for j,area in enumerate(AREAS):
    fraction=np.isfinite(draws[:,j]).mean()
    reliable=bool(points.accepted.iloc[j] and fraction>=.8)
    ci=np.quantile(draws[np.isfinite(draws[:,j]),j],[.025,.975]) if reliable else [np.nan,np.nan]
    summary_rows.append({'label':area,'mean':points.tau_ms.iloc[j] if reliable else np.nan,
                         'ci_low':ci[0],'ci_high':ci[1],'n_mice':n,
                         'bootstrap_valid_fraction':fraction,'r2':points.r2.iloc[j],
                         'fit_reason':points.reason.iloc[j],'reliable':reliable})
summary=pd.DataFrame(summary_rows)
display(summary)
permutation_jobs=[]
for i,j in combinations(range(3),2):
    valid=np.isfinite(draws[:,i])&np.isfinite(draws[:,j])
    reliable=summary.reliable.iloc[i] and summary.reliable.iloc[j] and valid.mean()>=.8
    if reliable:
        swaps=np.random.default_rng(10+100*i+j).integers(0,2,size=(9999,n))
        shift=(swaps[:,:,None]*(values[:,j]-values[:,i])[None,:,:]).mean(axis=1)
        permutation_jobs.append((i,j,np.stack([pooled[i]+shift,pooled[j]-shift],axis=1)))
curves_to_fit=np.concatenate([job[2].reshape(-1,len(lags)) for job in permutation_jobs]) if permutation_jobs else np.empty((0,len(lags)))
'''),code(PROFILE),code(r'''
test_rows=[]
cursor=0
for i,j in combinations(range(3),2):
    valid=np.isfinite(draws[:,i])&np.isfinite(draws[:,j])
    reliable=summary.reliable.iloc[i] and summary.reliable.iloc[j] and valid.mean()>=.8
    p=np.nan
    interval=[np.nan,np.nan]
    difference=summary['mean'].iloc[i]-summary['mean'].iloc[j]
    if reliable:
        taus=fit_results.tau_raw_ms.to_numpy()[cursor:cursor+19998].reshape(9999,2)
        cursor+=19998
        null=taus[:,0]-taus[:,1]
        p=(1+np.count_nonzero(abs(null)>=abs(difference)-1e-10))/10000
        interval=np.quantile(draws[valid,i]-draws[valid,j],[.025,.975])
    test_rows.append({'label_a':i+1,'label_b':j+1,'difference':difference,
                      'ci_low':interval[0],'ci_high':interval[1],'p':p,'reliable':bool(reliable)})
tests=pd.DataFrame(test_rows)
p=tests.p.fillna(1.).to_numpy()
rank=np.argsort(p)
adjusted=np.empty(3)
adjusted[rank]=np.minimum(1.,np.maximum.accumulate(p[rank]*np.arange(3,0,-1)))
tests['p_holm']=np.where(tests.p.notna(),adjusted,np.nan)
tests['reject_holm']=tests.p_holm<.05
display(tests)
leader=int(summary.loc[summary.reliable,'mean'].idxmin())+1
descriptive_choice=leader
computed_choice=4 if not summary.reliable.all() else leader
answer=f'Area {leader} has the shortest reliable point estimate; a uniquely shortest area across all three is not established because Area 2 lacks a reliable decay.'
display(Markdown('**'+answer+'**'))
fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharex=True,constrained_layout=True)
for j,ax in enumerate(axes):
    ax.plot(lags,pooled[j],'o',label='Mean ACF')
    point=points.iloc[j]
    ax.plot(lags,point.amplitude*np.exp(-lags/point.tau_raw_ms)+point.offset,label='Profile fit')
    ax.set(title=f'Area {j+1}: {point.reason}',xlabel='Lag (ms)',ylabel='Across-trial Pearson correlation')
axes[0].legend()
plt.show()
OUT.mkdir(parents=True,exist_ok=True)
acf.to_csv(OUT/'recording_acf.csv',index=False)
''')]
finish(10,cells,"The PDF selects Area 3 while reporting n.a. for Area 2. Area 3 is shortest among the estimable areas; no unique winner across all three is established. The method text confuses bin widths with lags: the original estimator uses fixed 25-ms bins and 25–400-ms lags. Explicit profile refinement replaces function callbacks without changing the estimator.")

Q15_INFERENCE = r'''
all_summaries,all_tests=[],[]
for scale,scale_ms,column in [(1,2.,'mse_1'),(2,4.,'mse_2'),(3,6.,'mse_3'),(5,10.,'mse_5'),(0,0.,'auc')]:
    wide=per_mouse_mse.loc[per_mouse_mse.mouse.isin(cohort_mice)].pivot(index='mouse',columns='area',values=column).reindex(columns=AREAS).dropna().sort_index()
    key=('primary','full','mse',np.int64(scale),np.float64(scale_ms))
    SEED=np.random.SeedSequence([15,60,*hashlib.sha256(str(key).encode()).digest()[:8]])
''' + textwrap.indent(STATS.strip(),'    ') + r'''
    summary['scale']=scale
    tests['scale']=scale
    all_summaries.append(summary)
    all_tests.append(tests)
all_summaries=pd.concat(all_summaries,ignore_index=True)
all_tests=pd.concat(all_tests,ignore_index=True)
p=all_tests.p.to_numpy()
rank=np.argsort(p)
adjusted=np.empty(len(p))
adjusted[rank]=np.minimum(1.,np.maximum.accumulate(p[rank]*np.arange(len(p),0,-1)))
all_tests['p_holm']=adjusted
all_tests['reject_holm']=adjusted<.05
summary=all_summaries.loc[all_summaries.scale==0].copy()
tests=all_tests.loc[all_tests.scale==0].copy()
wide=per_mouse_mse.loc[per_mouse_mse.mouse.isin(cohort_mice)].pivot(index='mouse',columns='area',values='auc').reindex(columns=AREAS).dropna().sort_index()
values=wide.to_numpy()
display(summary)
display(tests)
'''

cells=[md("""
# Q15. LFP temporal complexity during stimulus to trial end

Reproduce the questionnaire's MSE estimator, with every calculation in linear cells. Read the original 500-Hz LFP. Before trial extraction, apply a 50-Hz notch (Q=30) and fourth-order 1–90 Hz Butterworth bandpass, forward/backward. Choose three valid channels per area with SeedSequence([15,mouse,area,20]). The reported means therefore describe **preprocessed** LFP, not untouched raw samples.

Trial criteria: finite strictly ordered events, unique starts/onsets, no overlap with the next trial, [stim_start,trial_end) inside a 1-s guarded LFP extent, duration ≤30 s and ≥500 samples. Exclude exact duplicate three-area LFP groups detected from current files. Reject channel segments with amplitude/difference robust z>20 or flat runs ≥100 ms.

At scales 1,2,3,5 samples (2,4,6,10 ms), nonoverlapping coarse-grain and discard the tail. Sample entropy uses m=2, radius 0.2×the original **filtered segment** SD at every scale, Chebyshev matches including equality, no self-matches, and equal template starts for m and m+1. Require ≥50 coarse samples, ≥20 m-matches and ≥5 extension matches. Normalize trapezoidal MSE AUC by 10−2 ms.

Retain channels with all four MSE estimates, take the channel **median** (at least 2/3 channels), intersect trials across all three areas, average trials within mouse, then mice equally. Use 10,000 paired mouse bootstrap intervals with the original deterministic group seeds, exact sign flips and Holm correction across the 15 scale/AUC contrasts. LZ78 with median binarization and five shuffled references is computed as a complementary metric. Neither entropy nor LZ identifies the richest neural computation; noise and spectra can increase these measures.
"""),setup(15,15,units="normalized MSE AUC (nats)"),code(r'''
from scipy import signal
from scipy.spatial import cKDTree
from numpy.lib.stride_tricks import sliding_window_view
SCALES=(1,2,3,5)
MSE_COLUMNS=['mse_1','mse_2','mse_3','mse_5']
recording_rows=[]
for folder in FOLDERS:
    hashes=[]
    for area in AREAS:
        with (folder/f'lfp_{area}.npy').open('rb') as stream:
            hashes.append(hashlib.file_digest(stream,'sha256').hexdigest())
    recording_rows.append({'mouse':int(folder.name),'folder':str(folder),'identity':':'.join(hashes)})
recordings=pd.DataFrame(recording_rows)
recordings['duplicate_lfp']=recordings.identity.duplicated(keep=False)
display(recordings.drop(columns='identity'))
b,a=signal.iirnotch(50.,Q=30,fs=FS)
sos=np.vstack([signal.tf2sos(b,a),signal.butter(4,(1.,90.),btype='bandpass',fs=FS,output='sos')])
score_rows,quality_rows,channel_rows,segment_rows=[],[],[],[]
for record in recordings.itertuples():
    folder=Path(record.folder)
    mouse=record.mouse
    raw_arrays=[np.load(folder/f'lfp_{area}.npy',mmap_mode='r') for area in AREAS]
    n_samples=raw_arrays[0].shape[-1]
    assert all(raw.shape[-1]==n_samples for raw in raw_arrays)
    trials=pd.read_csv(folder/'trial_data.csv')
    events=trials[EVENTS].to_numpy(float)
    status=np.full(len(trials),'ok',dtype=object)
    starts=np.unique(events[np.isfinite(events[:,0]),0])
    next_i=np.searchsorted(starts,events[:,0],side='right')
    following=np.full(len(trials),np.inf)
    has_next=next_i<len(starts)
    following[has_next]=starts[next_i[has_next]]
    safe=np.where(np.isfinite(events[:,[1,3]]),events[:,[1,3]],0.)
    bounds=np.ceil(safe*FS-1e-8).astype(np.int64)
    checks=[(~np.isfinite(events).all(axis=1),'nonfinite_event'),
            (~(np.diff(events,axis=1)>0).all(axis=1),'invalid_event_order'),
            (trials.trial_start.duplicated(keep=False).to_numpy(),'duplicate_trial_start'),
            (trials.stim_start.duplicated(keep=False).to_numpy(),'duplicate_stimulus'),
            (events[:,3]>following+1e-9,'overlaps_next_trial'),
            ((events[:,1]<1.)|(events[:,3]>n_samples/FS-1.),'outside_guarded_lfp'),
            ((events[:,3]-events[:,1])>30.,'duration_above_cap'),
            ((bounds[:,1]-bounds[:,0])<500,'too_short')]
    for mask,reason in checks:
        status[(status=='ok')&mask]=reason
    quality_rows.extend({'mouse':mouse,'trial_row':i,'status':s,'duplicate_lfp':record.duplicate_lfp}
                        for i,s in enumerate(status))
    if record.duplicate_lfp:
        continue
    eligible_trials=np.flatnonzero(status=='ok')
    for area,raw in zip(AREAS,raw_arrays):
        if raw.ndim==1:
            raw=raw[None,:]
        channel_info=[]
        for channel in range(len(raw)):
            x=np.asarray(raw[channel],float)
            finite=np.isfinite(x).all()
            center=np.median(x[::10]) if finite else np.nan
            robust_sd=1.482602218505602*np.median(abs(x[::10]-center)) if finite else np.nan
            differences=np.diff(x)[::10]
            diff_center=np.median(differences) if finite else np.nan
            diff_sd=1.482602218505602*np.median(abs(differences-diff_center)) if finite else np.nan
            channel_info.append({'mouse':mouse,'area':area,'channel':channel,'center':center,
                                 'robust_sd':robust_sd,'diff_center':diff_center,'diff_sd':diff_sd,
                                 'valid':bool(finite and robust_sd>0 and diff_sd>0)})
        good=[r['channel'] for r in channel_info if r['valid']]
        assert len(good)>=3
        chosen=np.sort(np.random.default_rng(np.random.SeedSequence([15,mouse,area,20])).choice(good,3,replace=False))
        for row in channel_info:
            row['selected']=row['channel'] in chosen
        channel_rows.extend(channel_info)
        for channel in chosen:
            info=channel_info[channel]
            filtered=signal.sosfiltfilt(sos,np.asarray(raw[channel],float))
            for trial_row in eligible_trials:
                left,right=bounds[trial_row]
                original=np.asarray(raw[channel,left:right],float)
                z=np.max(abs(original-info['center']))/info['robust_sd']
                dz=np.max(abs(np.diff(original)-info['diff_center']))/info['diff_sd']
                edge=np.diff(np.r_[False,np.diff(original)==0,False].astype(np.int8))
                flat_starts,flat_stops=np.flatnonzero(edge==1),np.flatnonzero(edge==-1)
                flat=int(np.max(flat_stops-flat_starts))+1 if len(flat_starts) else 1
                artifact_ok=np.isfinite([z,dz]).all() and max(z,dz)<=20 and flat<50
                segment_rows.append({'mouse':mouse,'area':area,'channel':int(channel),'trial_row':int(trial_row),
                                     'amplitude_z':z,'difference_z':dz,'flat_samples':flat,'artifact_ok':artifact_ok})
                if not artifact_ok:
                    continue
                x=filtered[left:right]
                radius=.2*np.std(x)
                curve=[]
                match_counts=[]
                for scale in SCALES:
                    n_coarse=len(x)//scale
                    coarse=x[:n_coarse*scale].reshape(n_coarse,scale).mean(axis=1)
                    entropy=np.nan
                    a_count,b_count=0,0
                    if n_coarse>=50 and radius>0:
                        templates=sliding_window_view(coarse,3)
                        tree_m=cKDTree(templates[:,:2])
                        tree_m1=cKDTree(templates)
                        count=len(templates)
                        b_count=int(round((tree_m.count_neighbors(tree_m,radius,p=np.inf)-count)/2))
                        a_count=int(round((tree_m1.count_neighbors(tree_m1,radius,p=np.inf)-count)/2))
                        assert 0<=a_count<=b_count
                        if b_count>=20 and a_count>=5:
                            entropy=-np.log(a_count/b_count)
                    curve.append(entropy)
                    match_counts.append((a_count,b_count))
                bits=(x>np.median(x)).astype(np.uint8)
                rng=np.random.default_rng(np.random.SeedSequence([15,mouse,area,int(channel),int(trial_row),30]))
                bit_sequences=[bits]+[rng.permutation(bits) for _ in range(5)]
                phrase_counts=[]
                for sequence in bit_sequences:
                    children=np.full((len(sequence)+1,2),-1,dtype=np.int64)
                    node,last,count=0,0,0
                    for bit in sequence:
                        child=children[node,bit]
                        if child==-1:
                            last+=1
                            children[node,bit]=last
                            count+=1
                            node=0
                        else:
                            node=child
                    if node!=0:
                        count+=1
                    phrase_counts.append(count)
                row={'mouse':mouse,'area':area,'channel':int(channel),'trial_row':int(trial_row),
                     'lz':phrase_counts[0]/np.mean(phrase_counts[1:]),
                     'lz_raw':phrase_counts[0]*np.log2(len(x))/len(x)}
                row.update(dict(zip(MSE_COLUMNS,curve)))
                row.update({f'matches_{scale}':str(matches) for scale,matches in zip(SCALES,match_counts)})
                score_rows.append(row)
    print('Mouse',mouse,':',len(eligible_trials),'eligible trials; MSE and LZ complete',flush=True)
scores=pd.DataFrame(score_rows)
quality=pd.DataFrame(quality_rows)
display(quality.groupby('status').size().rename('trial_rows').to_frame())
display(pd.DataFrame(segment_rows).groupby(['area','artifact_ok']).size().rename('segments').to_frame())
OUT.mkdir(parents=True,exist_ok=True)
scores.to_csv(OUT/'channel_trial_complexity.csv',index=False)
quality.to_csv(OUT/'trial_quality.csv',index=False)
pd.DataFrame(channel_rows).to_csv(OUT/'channel_quality.csv',index=False)
pd.DataFrame(segment_rows).to_csv(OUT/'segment_quality.csv',index=False)
'''),code(r'''
# Optional restart at this cell uses only exports from this notebook's raw scan.
# Validate the original input manifest before resuming; Run All computes scores above.
if 'scores' not in globals():
    checkpoint_manifest=pd.read_csv(ROOT/'final/results/input_audit/current_input_manifest.csv')
    for item in checkpoint_manifest.loc[checkpoint_manifest.name.isin(['lfp_1.npy','lfp_2.npy','lfp_3.npy','trial_data.csv'])].itertuples():
        with Path(item.path).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==item.sha256, item.path
    scores=pd.read_csv(OUT/'channel_trial_complexity.csv')
    recordings=pd.read_csv(ROOT/'final/results/input_audit/current_recordings.csv')
    MSE_COLUMNS=['mse_1','mse_2','mse_3','mse_5']
    print('Resumed this notebook’s own raw metrics after checking all LFP/trial input hashes.')
valid=scores.loc[np.isfinite(scores[MSE_COLUMNS]).all(axis=1)]
trial_mse=valid.groupby(['mouse','area','trial_row'])[MSE_COLUMNS].median()
n_channels=valid.groupby(['mouse','area','trial_row']).channel.nunique()
trial_mse=trial_mse.loc[n_channels>=2].reset_index()
complete=trial_mse.groupby(['mouse','trial_row']).area.nunique()
complete=complete[complete==3].reset_index()[['mouse','trial_row']]
trial_mse=trial_mse.merge(complete,on=['mouse','trial_row'],how='inner')
assert trial_mse.groupby(['mouse','trial_row']).area.nunique().eq(3).all()
trial_mse['auc']=np.trapezoid(trial_mse[MSE_COLUMNS].to_numpy(),[2.,4.,6.,10.],axis=1)/8
per_mouse_mse=trial_mse.groupby(['mouse','area'],as_index=False)[MSE_COLUMNS+['auc']].mean()
display(per_mouse_mse)
arithmetic_channels=valid.copy()
arithmetic_channels['auc']=np.trapezoid(arithmetic_channels[MSE_COLUMNS].to_numpy(),[2.,4.,6.,10.],axis=1)/8
arithmetic_trials=arithmetic_channels.groupby(['mouse','area','trial_row']).auc.mean().reset_index()
arithmetic_trials=arithmetic_trials.merge(trial_mse[['mouse','area','trial_row']],on=['mouse','area','trial_row'])
arithmetic_mice=arithmetic_trials.groupby(['mouse','area']).auc.mean().reset_index()
print('PDF-prose sensitivity: arithmetic channel AUC versus the original channel-median curve estimator')
estimator_check=per_mouse_mse[['mouse','area','auc']].rename(columns={'auc':'original_median_curve_auc'}).merge(
    arithmetic_mice.rename(columns={'auc':'arithmetic_channel_auc'}),on=['mouse','area'])
display(estimator_check.groupby('area')[['original_median_curve_auc','arithmetic_channel_auc']].mean())
print('Retained complete MSE trials per mouse:')
display(trial_mse.groupby('mouse').trial_row.nunique().to_frame())
cohort_mice=recordings.loc[~recordings.duplicate_lfp,'mouse'].tolist()
'''),code(Q15_INFERENCE),code(ANSWER),code(PLOT),code(r'''
fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
for area in AREAS:
    row=per_mouse_mse.loc[per_mouse_mse.area==area,MSE_COLUMNS].mean()
    ax.plot([2,4,6,10],row,'-o',label=f'Area {area}')
ax.set(xlabel='Coarse-graining width (ms)',ylabel='Sample entropy (nats)',title='Complete-trial mean MSE curves')
ax.legend()
plt.show()
valid_lz=scores.loc[np.isfinite(scores.lz)]
trial_lz=valid_lz.groupby(['mouse','area','trial_row']).agg(lz=('lz','median'),n_channels=('channel','nunique')).reset_index()
trial_lz=trial_lz.loc[trial_lz.n_channels>=2]
complete=trial_lz.groupby(['mouse','trial_row']).area.nunique()
complete=complete[complete==3].reset_index()[['mouse','trial_row']]
trial_lz=trial_lz.merge(complete,on=['mouse','trial_row'])
print('Complementary shuffled-reference LZ78 ratios (mouse means, then equal-mouse area means):')
per_mouse_lz=trial_lz.groupby(['mouse','area']).lz.mean().unstack()
display(per_mouse_lz)
display(per_mouse_lz.mean().rename('mean_lz_ratio').to_frame())
per_mouse_lz.to_csv(OUT/'per_mouse_lz.csv')
''')]
finish(15,cells,"The PDF's 'no mice excluded' claim conflicts with its quoted 16-mouse result, which excluded both historical duplicate-LFP mice 11/12. It also omits 1–90-Hz/notch preprocessing and says channels were averaged, whereas the original implementation used channel medians. Current and historical cohorts are shown separately; raw samples are never replaced or rescaled.")

# Explicit historical-input sensitivities. The main comparisons retain current inputs.
for q in [5,6]:
    transform = """historical_wide=wide.copy()
historical_wide.loc['12']=historical_wide.loc['11']""" if q==2 else (
        """historical_wide=wide.copy()
historical_wide.loc[12]=historical_wide.loc[11]""" if q==9 else (
        "historical_wide=wide.drop(index=['12'],errors='ignore')" if q==8 else
        "historical_wide=wide.drop(index=[11,12],errors='ignore')"))
    explanation = ("The original input hashes show that the former mouse-12 LFPs were byte-identical to mouse 11. For this sensitivity only, substitute mouse 11's measured regional summaries for mouse 12's summaries to reconstruct that old LFP input. This is a historical reproduction, not an independent-animal analysis." if q in [2,9] else
                   "For this sensitivity only, use the original exclusion cohort: omit mouse 12 for the former alignment failure, and omit both 11/12 where the historical analysis excluded the duplicate LFP group. Current raw measurements for all other mice are unchanged by the input audit.")
    extra = "\nif 'descriptive_choice' in globals():\n    descriptive_choice=computed_choice\n" if q==6 else ""
    sensitivity = [md("Historical-input sensitivity\n\n"+explanation),code("PRIMARY_OUT=OUT\n"+transform+"\nwide=historical_wide\nOUT=PRIMARY_OUT/'historical_inputs'\n"+STATS),code(ANSWER+extra),code("METHOD_AUDIT='Explicit historical-input sensitivity; not the current-input primary result. '\n"+COMPARE)]
    NOTEBOOKS[q].extend(sensitivity)

NOTEBOOKS[15].extend([md("Historical 16-mouse cohort\n\nThe printed questionnaire values used neither mouse 11 nor mouse 12. Excluding those two here reproduces that specific historical cohort from the unchanged raw inputs of its other 16 mice. This sensitivity also checks the estimator independently of the corrected mouse-12 input."),code("PRIMARY_OUT=OUT\ncohort_mice=[m for m in recordings.mouse if m not in [11,12]]\nOUT=PRIMARY_OUT/'historical_inputs'\n"+Q15_INFERENCE),code(ANSWER),code("METHOD_AUDIT='Historical 16-mouse cohort, explicitly excluding mice 11/12 as in the original analysis. The PDF method text omits those exclusions, filtering, and channel medians.'\n"+COMPARE)])

AUDIT_CELLS.extend([md("Verify the compiled spike input against the current raw spike counts. This checks that Q1/Q4 and the raw-spike questions use the same unit assignments and spike counts; it does not replace an acquisition-clock calibration."),code(r'''
compiled=pd.read_pickle(DATA/'output'/'full_dataset.pkl')
compiled_counts=compiled.groupby(['num_rec','brain_area','clusters']).size().rename('compiled_count').reset_index()
compiled_counts['num_rec']=compiled_counts.num_rec.astype(int)
raw_rows=[]
for folder in FOLDERS:
    mouse=int(folder.name)
    times=np.load(folder/'spikes.npy').ravel()
    clusters=np.load(folder/'clusters.npy').ravel()
    mapping=np.load(folder/'brain_area.npy',allow_pickle=True).item()
    c,n=np.unique(clusters,return_counts=True)
    counts=dict(zip(c,n))
    for cid,area in zip(mapping['cluster_id'],mapping['brain_area']):
        raw_rows.append({'num_rec':mouse,'brain_area':area,'clusters':cid,'raw_count':counts.get(cid,0)})
count_check=compiled_counts.merge(pd.DataFrame(raw_rows),on=['num_rec','brain_area','clusters'],how='outer')
count_check['matches']=count_check.compiled_count.eq(count_check.raw_count)
assert count_check.matches.all(), 'Compiled and raw spike counts differ.'
print('Matching mouse/area/neuron spike counts:',len(count_check))
display(count_check.groupby('brain_area').agg(neurons=('matches','size'),matching=('matches','sum')))
del compiled
'''),md("Check notebook structure and execution. Custom function/class definitions, lambdas, local analysis-module imports, and hidden exec/runpy wrappers are disallowed. Each notebook must have executed code cells, embedded outputs and a questionnaire comparison. The builder and execution helper are optional packaging tools; notebook analysis never imports them."),code(r'''
import ast,nbformat
structure_rows=[]
for question in range(1,16):
    path=ROOT/'final'/f'Q{question}.ipynb'
    notebook=nbformat.read(path,as_version=4)
    nbformat.validate(notebook)
    code_cells=[c for c in notebook.cells if c.cell_type=='code']
    nodes=[node for cell in code_cells for node in ast.walk(ast.parse(cell.source))]
    forbidden=[node for node in nodes if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda))]
    local_imports=[node.module for node in nodes if isinstance(node,ast.ImportFrom) and node.module and (node.module.startswith('q') and node.module[1:2].isdigit())]
    wrappers=[node.func.id for node in nodes if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ['exec','eval','compile']]
    errors=[output for cell in code_cells for output in cell.get('outputs',[]) if output.output_type=='error']
    executed=all(cell.execution_count is not None for cell in code_cells)
    output_count=sum(len(c.get('outputs',[])) for c in code_cells)
    assert not forbidden and not local_imports and not wrappers and not errors
    assert executed and output_count>0
    assert any('questionnaire_comparison.csv' in c.source for c in code_cells)
    structure_rows.append({'question':question,'code_cells':len(code_cells),'custom_functions':len(forbidden),
                            'executed':executed,'outputs':output_count,'errors':len(errors)})
structure=pd.DataFrame(structure_rows)
display(structure)
structure.to_csv(ROOT/'final'/'results'/'notebook_validation.csv',index=False)
'''),md("Independent numerical checks against the existing scientific analyses. These are cross-checks of the new raw-data implementations, not the inputs that generate their answers. Q5/Q6/Q15 use explicitly labeled historical cohorts when comparing against historical result tables."),code(r'''
cross_checks=[]
# Store each expected/current numeric array and its numerical tolerance.
reference_checks=[]
old=pd.read_csv(ROOT/'q1_symmetry_results/animal_area_means.csv').set_index('mouse')
new=pd.read_csv(ROOT/'final/results/Q1/estimates.csv')
reference_checks.append((1,'Full-precision neuron-rate reconstruction',new['mean'].to_numpy(),old[['1','2','3']].mean().to_numpy(),1e-12))
old=pd.read_csv(ROOT/'q2_results/neurodsp_band_power_stats.csv').sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q2/estimates.csv')
reference_checks.append((2,'NeuroDSP integrated power and numeric-order BCa CIs',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_power','CI95_lower','CI95_upper']].to_numpy(),1e-18))
old=pd.read_csv(ROOT/'q3_results/counts_by_threshold.csv').rename(columns={'recording':'mouse','brain_area':'area','raw_channel_start':'group_start','n_detections':'old_count'})
old=old.loc[old.upper_sd.isin([3.,4.,5.,10.])]
old['detector']='envelope_'+old.upper_sd.astype(int).astype(str)+'sd'
new=pd.read_csv(ROOT/'final/results/Q3/candidate_group_counts.csv')
joined=new.merge(old[['mouse','area','group_start','detector','old_count']],on=['mouse','area','group_start','detector'])
joined=joined.loc[joined.mouse!=12]
qnew,qold=joined['count'].to_list(),joined.old_count.to_list()
for mouse in sorted(set(new.mouse)-{12}):
    old=pd.read_csv(ROOT/f'q3_results/animal_{mouse}_all_swr_10sd_quadratic_diff_criterium/group_summary.csv')
    old=old.rename(columns={'recording':'mouse','brain_area':'area','raw_channel_start':'group_start','n_candidates':'old_count'})
    joined=new.loc[(new.mouse==mouse)&(new.detector=='filtered_quadratic')].merge(old[['mouse','area','group_start','old_count']],on=['mouse','area','group_start'])
    qnew.extend(joined['count'])
    qold.extend(joined.old_count)
reference_checks.append((3,'Both ripple candidate detectors on unchanged historical inputs',np.asarray(qnew),np.asarray(qold),0.))
old=pd.read_csv(ROOT/'q4_results'/'bootstrap_area_summary.csv').sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q4/estimates.csv')
reference_checks.append((4,'STTC means and BCa CIs',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_STTC','CI95_lower','CI95_upper']].to_numpy(),1e-12))
old=pd.read_csv(ROOT/'q7_results_petersen2021/area_summary_narrow_interneurons.csv').sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q7/estimates.csv')
reference_checks.append((7,'Petersen narrow-waveform percentages',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_percent','CI95_lower_percent','CI95_upper_percent']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'phase_locking_results/20261128_131518_391600/area_summary.csv').sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q8/estimates.csv')
reference_checks.append((8,'PPC phase interpolation and whole-mouse inference',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_PPC','CI95_low','CI95_high']].to_numpy(),1e-12))
old=pd.read_csv(ROOT/'q9_30_50hz_results/beta_mean_bootstrap_summary.csv').sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q9/estimates.csv')
reference_checks.append((9,'Robust signed beta and independent-seed CIs',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_beta','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'final/q10_classical_results/20261128_134600_549751/area_summary.csv')
old=old.loc[old.variant=='primary_25ms'].sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q10/estimates.csv')
reference_checks.append((10,'Classical callback-free profile fit',new[['mean','ci_low','ci_high']].to_numpy(),old[['tau_ms','ci_low_ms','ci_high_ms']].to_numpy(),1e-3))
old=pd.read_csv(ROOT/'q11_results/area_summary.csv')
old=old.loc[(old.variant=='matched')&(old.representation=='nested_selected')&(old.metric=='balanced_accuracy')].sort_values('brain_area')
new=pd.read_csv(ROOT/'final/results/Q11/estimates.csv')
reference_checks.append((11,'Nested held-out A decoding',new[['mean','ci_low','ci_high']].to_numpy(),100*old[['estimate','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q12_results/segment_summary.csv')
old=old.loc[(old.variant=='full_phase')&(old.method=='logistic')&(old.population=='all_units')&(old.metric=='balanced_accuracy')].set_index('segment').reindex(['foreperiod','stimulus_to_outcome','outcome_to_end'])
new=pd.read_csv(ROOT/'final/results/Q12/estimates.csv')
reference_checks.append((12,'C decoding in three full phases',new[['mean','ci_low','ci_high']].to_numpy(),100*old[['estimate','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q13_results/area_summary.csv',dtype={'n_setting':str})
old=old.loc[(old.variant=='counts_trial_weighted')&(old.segment=='full')&(old.bin_ms==20)&(old.n_setting=='5')].sort_values('area')
new=pd.read_csv(ROOT/'final/results/Q13/estimates.csv')
reference_checks.append((13,'Equal-trial-weighted 5-neuron PR',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q14_results/area_summary.csv')
old=old.loc[(old.condition=='full_recording')&(old.variant=='all_positive')&(old.dt_ms==5)].sort_values('area')
new=pd.read_csv(ROOT/'final/results/Q14/estimates.csv')
reference_checks.append((14,'5-ms positive-weight all-neuron modularity',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_q','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q5_coherence_results/summary.csv')
old=old.loc[(old.variant=='full_recording')&(old.band=='broadband')].sort_values('pair')
new=pd.read_csv(ROOT/'final/results/Q5/historical_inputs/estimates.csv')
reference_checks.append((5,'Historical 16-mouse broadband coherence',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean_coherence','ci95_low','ci95_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q6_results/bootstrap_spikes_lfp_summary.csv').set_index('direction').reindex(['1->2','3->2','3->1'])
new=pd.read_csv(ROOT/'final/results/Q6/historical_inputs/estimates.csv')
reference_checks.append((6,'Historical 15-mouse six-signal spikes-to-LFP GC',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean','ci_low','ci_high']].to_numpy(),1e-10))
old=pd.read_csv(ROOT/'q15_results/area_summary.csv')
old=old.loc[(old.cohort=='primary')&(old.setting=='full')&(old.metric=='mse')&(old.scale==0)].sort_values('area')
new=pd.read_csv(ROOT/'final/results/Q15/historical_inputs/estimates.csv')
reference_checks.append((15,'Historical 16-mouse MSE AUC',new[['mean','ci_low','ci_high']].to_numpy(),old[['mean','ci_low','ci_high']].to_numpy(),1e-10))
old_lz=pd.read_csv(ROOT/'q15_results/per_mouse.csv')
old_lz=old_lz.loc[(old_lz.cohort=='primary')&(old_lz.setting=='full')&(old_lz.metric=='lz')&(old_lz.scale==0)]
old_lz=old_lz.pivot(index='mouse',columns='area',values='value').sort_index()
new_lz=pd.read_csv(ROOT/'final/results/Q15/per_mouse_lz.csv',index_col='mouse').rename(columns={'1':1,'2':2,'3':3})
new_lz=new_lz.reindex(index=old_lz.index,columns=[1,2,3])
assert np.allclose(new_lz.to_numpy(),old_lz.to_numpy(),atol=1e-12,rtol=0), 'Explicit LZ78 loops differ from the original Numba implementation.'
print('Explicit LZ78 versus original Numba: all historical mouse/area summaries agree.')
for question,description,new,old,tolerance in reference_checks:
    matching=bool(new.shape==old.shape and np.allclose(new,old,atol=tolerance,rtol=0,equal_nan=True))
    differences=np.abs(new-old)
    maximum=float(np.nanmax(differences)) if np.isfinite(differences).any() else 0.
    cross_checks.append({'question':question,'check':description,'max_abs_difference':maximum,
                         'tolerance':tolerance,'passed':matching})
cross_checks=pd.DataFrame(cross_checks).sort_values('question')
display(cross_checks)
cross_checks.to_csv(ROOT/'final/results/numerical_cross_checks.csv',index=False)
assert cross_checks.passed.all(), 'Inspect the failed independent numerical comparisons above.'
''')])

AUDIT_CELLS.extend([md("Read the completed verification report. Printed-precision checks include n.a. fields; n.a. agrees only with an unavailable estimate, never with zero. Historical checks are labeled and do not substitute for the current-input results."),code(r'''
report_rows=[]
for question in range(1,16):
    path=ROOT/'final/results'/f'Q{question}'
    primary=json.loads((path/'answer.json').read_text())
    historical=path/'historical_inputs'/'answer.json'
    old=json.loads(historical.read_text()) if historical.exists() else None
    estimates=pd.read_csv(path/'estimates.csv')
    convention=primary.get('questionnaire_convention_choice',primary['computed_choice'])
    if question==10:
        convention=int(estimates.loc[estimates['mean'].idxmin(),'label'])
    report_rows.append({'question':question,'PDF_option':primary['questionnaire_choice'],
                        'current_qualified_option':primary['computed_choice'],
                        'questionnaire_convention_option':convention,
                        'current_fields_matching':str(primary['numeric_fields_matching'])+'/9',
                        'historical_fields_matching':str(old['numeric_fields_matching'])+'/9' if old else '',
                        'current_mice':primary['n_mice'],'historical_mice':old['n_mice'] if old else np.nan})
report=pd.DataFrame(report_rows)
recommendation_reasons={
    1:'Area 2 has the lowest mean firing rate with support against both alternatives.',
    2:'Area 3 has the highest broadband power; use corrected area labels and computed intervals.',
    3:'Confirmed physiological SWR density is unavailable; retain candidate counts separately.',
    4:'Area 2 leads descriptively but does not exceed both alternatives in corrected comparisons.',
    5:'Pair 2-3 leads descriptively but does not significantly exceed pair 1-2.',
    6:'The VAR diagnostic coverage gate fails; a descriptive 3->1 maximum is insufficient for a validated directional winner.',
    7:'Area 3 has the highest supported narrow-waveform fraction under the documented putative-FS classifier.',
    8:'Area 3 has the highest supported within-area PPC.',
    9:'Area 1 has the highest supported signed spectral beta; retain its interpretation as an indirect excitation proxy.',
    10:'Area 2 has no reliable decay estimate, so a shortest timescale across all three areas cannot be established.',
    11:'Area 3 has the highest mean balanced accuracy but does not significantly exceed both other areas.',
    12:'Stimulus-to-outcome leads descriptively but does not significantly exceed outcome-to-end.',
    13:'Area 1 has the highest supported five-neuron participation ratio.',
    14:'A uniquely lowest area is unsupported at 5 ms and the descriptive minimum changes across timescales.',
    15:'Area 1 has the highest supported normalized MSE AUC in the current cohort.',
}
recommendation_labels={5:['Areas 1-2','Areas 1-3','Areas 2-3'],
                       6:['Area 1 -> Area 2','Area 3 -> Area 2','Area 3 -> Area 1'],
                       12:['Trial start -> stimulus','Stimulus -> outcome','Outcome -> trial end']}
recommended_answers=[]
for row in report.itertuples():
    option=int(row.current_qualified_option)
    labels=recommendation_labels.get(row.question,['Area 1','Area 2','Area 3'])
    recommended_answers.append(labels[option-1] if option<4 else 'Not enough evidence for a unique answer')
report['recommended_option']=report.current_qualified_option.astype(int)
report['recommended_answer']=recommended_answers
report['recommendation_reason']=report.question.map(recommendation_reasons)
report['choice_made_automatically']=True
display(Markdown('**Automatic choices requested by the user**\n\nProceed with the recommended choices without clarification questions, and record decisions and assumptions here. Recommendations use the current-input inference rules. The original questionnaire selections remain visible for comparison.'))
display(report[['question','recommended_option','recommended_answer','recommendation_reason']])
automatic_decisions=pd.DataFrame([
    {'decision':'Questionnaire answers','recommended_choice':'Use the current-input inference option for every scientific question.','reason':'A unique winner requires corrected support against both alternatives and any required diagnostic qualification.'},
    {'decision':'Q6 directionality','recommended_choice':'Option 4: not enough evidence for a unique answer.','reason':'Retain 3->1 as the descriptive leader; insufficient qualified VAR coverage prevents a validated directionality claim.'},
    {'decision':'Q10 timescale','recommended_choice':'Option 4: not enough evidence for a unique answer.','reason':'Retain Area 3 as shortest among estimable areas; Area 2 is unavailable.'},
    {'decision':'Input version','recommended_choice':'Current raw files are primary; historical cohorts are separate sensitivities.','reason':'The mouse-12 LFP files differ from older Q5/Q6/Q15 inputs; never replace current measurements to force agreement.'},
    {'decision':'Notebook implementation','recommended_choice':'Linear code and loops, with ordinary library calls and no custom definitions.','reason':'Interpret the requested step-by-step format consistently across all notebooks.'},
    {'decision':'Clock and independent unit','recommended_choice':'Retain the documented 500-Hz LFP clock, zero origin and recording-as-mouse convention.','reason':'These follow the supplied analysis assumptions; bounds and exact duplicate inputs are audited separately.'},
    {'decision':'Unavailable estimates','recommended_choice':'Keep n.a. and missing estimates unavailable.','reason':'Missing physiological validation or a failed fit cannot be interpreted as zero.'},
    {'decision':'Subjective ratings','recommended_choice':'Preserve the existing questionnaire ratings on pages 16-18.','reason':'Participant difficulty, confidence and expected consensus are not inferable from neural measurements.'},
])
display(automatic_decisions)
automatic_decisions.to_csv(ROOT/'final/results/automatic_decisions.csv',index=False)
display(report)
print('Qualified selected-option agreements:',int((report.PDF_option==report.current_qualified_option).sum()),'/15')
print('Questionnaire-convention selected-option agreements:',int((report.PDF_option==report.questionnaire_convention_option).sum()),'/15')
print('Independent numerical cross-checks passed:',int(cross_checks.passed.sum()),'/15')
display(Markdown("""
**Corrections and qualifications**

- Q1: Area 1 upper CI rounds to 9.16 Hz, rather than the printed 9.15.
- Q2: the numeric Area 1/Area 3 rows are swapped. Correct means in area order are 2.5419e−9, 1.1376e−8, 5.8481e−8 input units². Some printed CI limits also differ.
- Q3: candidate detection is reproducible; the n.a. fields concern unavailable confirmed SWR densities. Code cannot independently certify the author's visual inspection.
- Q4: means and the 'no unique strongest area' choice reproduce; the printed CIs differ from the stated BCa analysis.
- Q5: the printed values reproduce the historical 16-mouse cohort; current inputs give 18 mice. 'No differences' is inaccurate: two historical pairwise contrasts pass Holm correction, although neither top pair beats the other.
- Q6: the historical spikes→LFP means reproduce with 15 mice; four printed CI limits differ. The current cohort has 16 mice. Direction 3→1 leads descriptively, but diagnostic coverage does not establish valid directionality.
- Q7: Area 1 is 25.94%, rather than 25.91%; Area 3 upper CI rounds to 49.99%, rather than 49.98%.
- Q8: Area 3 lower CI rounds to 0.02113, rather than 0.02114; the selected answer is unchanged.
- Q9: all printed values reproduce with the signed 30–50 Hz robust slope.
- Q10: all printed values reproduce. Area 3 is shortest among the estimable areas; Area 2 is unavailable. The estimator uses fixed 25-ms bins and 25–400-ms lags, not bins of varying width.
- Q11–Q13: all printed values and selected choices reproduce.
- Q14: the 5-ms table and selected choice reproduce. At 100 ms, Area 1 versus Area 3 passes the 15-test Holm correction, so 'no differences' across all timescales is too broad.
- Q15: the printed MSE values reproduce the historical 16-mouse cohort, while the prose says no mice were excluded. The original estimator also applied notch/bandpass filtering and channel medians. Current inputs and their cohort are reported separately.
"""))
report.to_csv(ROOT/'final/results/final_verification_report.csv',index=False)
''')])

if __name__ == '__main__':
    if len(sys.argv) == 1 or 'audit' in sys.argv[1:]:
        audit_nb = nbf.v4.new_notebook(cells=AUDIT_CELLS)
        audit_nb.metadata.kernelspec = {'display_name':'Python 3','language':'python','name':'python3'}
        nbf.write(audit_nb, FINAL / '00_Verification.ipynb')
    write_notebooks()
