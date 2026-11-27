"""Q7: Python implementation of the Petersen et al. (2021) classification rules.

The notebook embeds this implementation. Run this file to produce the same outputs.
This is an independently implemented Python adaptation, not the MATLAB pipeline.
"""
# %% Imports and settings
from pathlib import Path
from dataclasses import dataclass, asdict, replace
from itertools import combinations
import hashlib
import json
import platform
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = 'https://doi.org/10.1016/j.neuron.2021.09.002'
FIT_SOURCE = 'https://github.com/petersenpeter/CellExplorer/blob/main/calc_CellMetrics/fit_ACG.m'
WAVE_SOURCE = 'https://github.com/petersenpeter/CellExplorer/blob/main/calc_CellMetrics/calc_waveform_metrics.m'
CLASS_SOURCE = 'https://github.com/petersenpeter/CellExplorer/blob/main/+celltype_classification/standard.m'
NARROW, WIDE, PYRAMIDAL, UNKNOWN = (
    'Narrow interneuron', 'Wide interneuron', 'Putative pyramidal', 'Unclassified')
TYPES = [NARROW, WIDE, PYRAMIDAL, UNKNOWN]
COLORS = {NARROW: '#2369a6', WIDE: '#25a6a0', PYRAMIDAL: '#d45a45', UNKNOWN: '#92989d',
          'Interneurons': '#2369a6', 'Others (putative pyramidal)': '#d45a45'}
PARAMS = ['tau_decay_ms', 'tau_rise_ms', 'decay_amplitude', 'rise_multiplier',
          'asymptote_Hz', 'refractory_ms', 'tau_burst_ms', 'burst_amplitude']
# Equation, initial point and bounds documented in fit_ACG.m (edited 21-09-2021).
START = np.array([20, 1, 30, 2, .5, 5, 1.5, 2.], float)
LOWER = np.array([1, .1, 0, 0, -30, 0, .1, 0.], float)
UPPER = np.array([500, 50, 500, 15, 50, 20, 5, 100.], float)


@dataclass(frozen=True)
class Settings:
    version: str = 'petersen2021-python-v1'
    fs: float = 30000.
    trough_to_peak_ms: float = .450  # Paper; current software defaults to .425.
    tau_rise_ms: float = 6.
    bin_ms: float = .5
    max_lag_ms: float = 50.
    max_nfev: int = 1500
    workers: int = 4
    bootstrap_repeats: int = 20000
    seed: int = 7


# %% Waveform measurements and exact autocorrelograms
def waveform_metrics(raw, fs=30000.):
    """Spline upsample to >=100 kHz; measure elapsed trough-to-following-peak time.

    No snippet time-zero metadata exist: locate the dominant extremum in the
    full snippet, orient it negative, then search its entire following tail.
    This explicit input adaptation replaces CellExplorer's supplied +/-0.25-ms
    time-zero search. Flat/nonfinite, edge and missing rebound waves are excluded.
    """
    raw = np.asarray(raw, float)
    empty = dict(ttp_ms=np.nan, halfwidth_ms=np.nan, waveform_valid=False,
                 waveform_reason='nonfinite_or_flat', polarity_flipped=False,
                 trough_sample=np.nan)
    axis = np.arange(-.8, 1.6001, 1/120.)
    if len(raw) < 4 or not np.isfinite(raw).all() or np.ptp(raw) <= 1e-12:
        return empty, np.full(len(axis), np.nan)
    v = raw - np.median(raw[:20])
    flipped = abs(v.max()) > abs(v.min())
    if flipped:
        v = -v
    oversample = int(np.ceil(100000/fs))
    t = np.arange(len(v))/fs*1000
    fine_t = np.arange((len(v)-1)*oversample+1)/(fs*oversample)*1000
    fine = CubicSpline(t, v)(fine_t)
    trough = int(np.argmin(fine))
    aligned = np.interp(axis, fine_t-fine_t[trough], fine/abs(fine[trough]),
                        left=np.nan, right=np.nan)
    result = dict(empty, polarity_flipped=flipped, trough_sample=trough/oversample)
    if trough < oversample or trough >= len(fine)-oversample:
        result['waveform_reason'] = 'edge_trough'
        return result, aligned
    peak = trough+1+int(np.argmax(fine[trough+1:]))
    if peak == len(fine)-1 or fine[peak] <= 0:
        result['waveform_reason'] = 'missing_or_edge_rebound'
        return result, aligned
    half = fine[trough]/2
    left = np.flatnonzero(fine[:trough] >= half)
    right = np.flatnonzero(fine[trough+1:] >= half)+trough+1
    width = np.nan
    if len(left) and len(right):
        a, b = left[-1], right[0]
        ta = fine_t[a]+(half-fine[a])/(fine[a+1]-fine[a])*(fine_t[a+1]-fine_t[a])
        tb = fine_t[b-1]+(half-fine[b-1])/(fine[b]-fine[b-1])*(fine_t[b]-fine_t[b-1])
        width = tb-ta
    result.update(ttp_ms=fine_t[peak]-fine_t[trough], halfwidth_ms=width,
                  waveform_valid=True, waveform_reason='ok')
    return result, aligned


def autocorrelogram(train, bin_ms=.5, max_lag_ms=50.):
    """All distinct spike pairs, nearest-center bins, both signs, no self-pairs.

    Returns 201 bins centered -50:0.5:50 ms, conditional rate count/(N*0.0005).
    No smoothing or recording-edge correction. Coincident distinct events count
    twice at zero; the center and +/-0.5-ms bins are suppressed ONLY for fitting.
    """
    train = np.asarray(train, float)
    if not np.isfinite(train).all() or np.any(np.diff(train) < 0):
        raise ValueError('Spike times must be finite and sorted.')
    half = int(round(max_lag_ms/bin_ms))
    positive = np.zeros(half+1, np.int64)
    dt = bin_ms/1000
    for offset in range(1, len(train)):
        diffs = train[offset:]-train[:-offset]
        diffs = diffs[diffs < (half+.5)*dt]
        if not len(diffs):
            break
        bins = np.floor(diffs/dt+.5).astype(np.int64)
        positive += np.bincount(bins, minlength=half+1)[:half+1]
    counts = np.r_[positive[:0:-1], 2*positive[0], positive[1:]]
    rate = counts/(len(train)*dt) if len(train) else np.zeros(len(counts))
    return counts, rate


# %% Triple-exponential ACG model and classification
def acg_model(x, p, jacobian=False):
    """CellExplorer's clipped triple-exponential model, with analytic derivatives."""
    a, b, c, d, e, f, g, h = p
    u = np.asarray(x)-f
    ea, eb, eg = np.exp(-u/a), np.exp(-u/b), np.exp(-u/g)
    linear = c*(ea-d*eb)+h*eg+e
    if not jacobian:
        return np.maximum(linear, 0)
    jac = np.column_stack((c*ea*u/a**2, -c*d*eb*u/b**2, ea-d*eb,
                           -c*eb, np.ones_like(u), c*(ea/a-d*eb/b)+h*eg/g,
                           h*eg*u/g**2, eg))
    jac[linear <= 0] = 0
    return jac


def fit_acg(rate, settings=Settings(), start=None):
    """Original starting point; SciPy bounded least squares, not MATLAB fit()."""
    half = int(round(settings.max_lag_ms/settings.bin_ms))
    x = np.arange(1, half+1)*settings.bin_ms
    y = np.asarray(rate[half+1:], float).copy()
    y[0] = 0  # fit_ACG.m zeroes the center and +/-0.5-ms bins.
    result = {name: np.nan for name in PARAMS}
    result.update(fit_success=False, fit_r2=np.nan, fit_nfev=0,
                  fit_bound_hit=False, fit_status='insufficient_acg')
    if not np.isfinite(y).all() or np.count_nonzero(y) < 3 or np.var(y) < 1e-12:
        return result, np.full(half, np.nan)
    fit = least_squares(lambda p: acg_model(x, p)-y, START if start is None else start,
                        jac=lambda p: acg_model(x, p, True), bounds=(LOWER, UPPER),
                        x_scale='jac', max_nfev=settings.max_nfev,
                        ftol=1e-8, xtol=1e-8, gtol=1e-8)
    predicted = acg_model(x, fit.x)
    r2 = 1-np.sum((predicted-y)**2)/np.sum((y-y.mean())**2)
    valid = bool(fit.success and np.isfinite(fit.x).all() and np.isfinite(r2))
    result.update(dict(zip(PARAMS, fit.x)))
    result.update(fit_success=valid, fit_r2=float(r2), fit_nfev=int(fit.nfev),
                  fit_bound_hit=bool(np.any(fit.active_mask != 0)),
                  fit_status='ok' if valid else 'optimizer_failed')
    return result, predicted


def classify(ttp, tau, waveform_valid=True, fit_success=True, threshold=.450, tau_threshold=6.):
    if not waveform_valid or not np.isfinite(ttp):
        return UNKNOWN
    if ttp <= threshold + 1e-12:
        return NARROW  # This decision does not require an ACG fit.
    if not fit_success or not np.isfinite(tau):
        return UNKNOWN
    return WIDE if tau > tau_threshold else PYRAMIDAL


# %% Load raw data with per-mouse checkpoints
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fit_one(wave, train, settings):
    metrics, aligned = waveform_metrics(wave, settings.fs)
    counts, rate = autocorrelogram(train, settings.bin_ms, settings.max_lag_ms)
    fitted, prediction = fit_acg(rate, settings)
    # A second initialization is a diagnostic, not the primary classification.
    alternative, _ = fit_acg(rate, settings, np.array([30, 8, 20, 1, 1, 1, 1, 1.]))
    label = classify(metrics['ttp_ms'], fitted['tau_rise_ms'], metrics['waveform_valid'],
                     fitted['fit_success'], settings.trough_to_peak_ms, settings.tau_rise_ms)
    alt_label = classify(metrics['ttp_ms'], alternative['tau_rise_ms'], metrics['waveform_valid'],
                         alternative['fit_success'], settings.trough_to_peak_ms, settings.tau_rise_ms)
    row = dict(metrics, **fitted, cell_type=label, n_spikes=len(train),
               alternative_tau_rise_ms=alternative['tau_rise_ms'],
               alternative_fit_r2=alternative['fit_r2'],
               alternative_fit_success=alternative['fit_success'], alternative_cell_type=alt_label,
               initialization_label_disagreement=(label != alt_label))
    return row, aligned, counts, rate, prediction


def run_analysis(data, out, settings=Settings(), recompute=False):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out/'checkpoints'
    checkpoint.mkdir(exist_ok=True)
    folders = sorted((p.parent for p in data.glob('*/*/waveforms.npy')), key=lambda p: int(p.name))
    if not folders:
        raise FileNotFoundError(f'No */*/waveforms.npy in {data}')
    tables, arrays, inputs = [], [], []
    with threadpool_limits(limits=1), parallel_config(backend='loky', inner_max_num_threads=1):
        for folder in folders:
            mouse = int(folder.name)
            files = [folder/name for name in ['waveforms.npy','brain_area.npy','spikes.npy','clusters.npy']]
            hashes = {p.name: sha256(p) for p in files}
            inputs.append(dict(mouse=mouse, folder=str(folder), sha256=hashes))
            signature = hashlib.sha256(json.dumps(dict(settings=asdict(settings), inputs=hashes),
                                                   sort_keys=True).encode()).hexdigest()
            meta_file = checkpoint/f'mouse_{mouse}.json'
            csv_file = checkpoint/f'mouse_{mouse}.csv'
            npz_file = checkpoint/f'mouse_{mouse}.npz'
            cached = (not recompute and meta_file.exists() and csv_file.exists() and npz_file.exists()
                      and json.loads(meta_file.read_text())['signature'] == signature)
            if cached:
                table = pd.read_csv(csv_file)
                with np.load(npz_file) as saved:
                    bundle = {k: saved[k] for k in saved.files}
                print(f'Mouse {mouse}: reused {len(table)} units', flush=True)
            else:
                waves = np.load(files[0])
                mapping = np.load(files[1], allow_pickle=True).item()
                spikes, clusters = np.load(files[2]), np.load(files[3])
                ids, areas = mapping['cluster_id'], mapping['brain_area']
                if waves.shape != (len(ids), 128) or len(ids) != len(np.unique(ids)):
                    raise ValueError(f'Waveform/cluster mapping invalid: {folder}')
                if len(areas) != len(ids) or not set(np.unique(areas)) <= {1,2,3}:
                    raise ValueError(f'Unexpected brain-area mapping: {folder}')
                if spikes.shape != clusters.shape or not np.isfinite(spikes).all():
                    raise ValueError(f'Invalid spike arrays: {folder}')
                if not set(np.unique(clusters)) <= set(ids):
                    raise ValueError(f'Unmapped clusters: {folder}')
                span = np.ptp(spikes)
                order = np.argsort(clusters, kind='stable')
                sorted_ids, times = clusters[order], spikes[order]
                trains = [np.sort(times[np.searchsorted(sorted_ids, cid, 'left'):
                                        np.searchsorted(sorted_ids, cid, 'right')]) for cid in ids]
                # Create workers only for fresh measurements. These per-unit
                # arrays do not need joblib's temporary memory-mapped files.
                fitted = Parallel(n_jobs=settings.workers, max_nbytes=None)(
                    delayed(fit_one)(wave, train, settings) for wave, train in zip(waves, trains))
                table = pd.DataFrame([r[0] for r in fitted])
                table.insert(0, 'cluster_id', ids)
                table.insert(0, 'brain_area', areas)
                table.insert(0, 'mouse', mouse)
                table['duration_observed_s'] = span
                table['firing_rate_Hz'] = table.n_spikes/span
                bundle = dict(raw_waveforms=waves, aligned_waveforms=np.stack([r[1] for r in fitted]),
                              acg_counts=np.stack([r[2] for r in fitted]),
                              acg_rate_Hz=np.stack([r[3] for r in fitted]),
                              fitted_positive_acg_Hz=np.stack([r[4] for r in fitted]))
                table.to_csv(csv_file, index=False)
                np.savez_compressed(npz_file, **bundle)
                meta_file.write_text(json.dumps(dict(signature=signature), indent=2))
                print(f'Mouse {mouse}: fitted {len(table)} units; '
                      f'{table.fit_success.sum()} converged ACGs', flush=True)
            tables.append(table)
            arrays.append(bundle)
    units = pd.concat(tables, ignore_index=True)
    # Checkpoints cache the expensive measurements; derive labels afresh so
    # floating-point equality at a published boundary is treated consistently.
    units['cell_type'] = [classify(r.ttp_ms, r.tau_rise_ms, r.waveform_valid, r.fit_success,
                                   settings.trough_to_peak_ms, settings.tau_rise_ms)
                          for r in units.itertuples()]
    units['alternative_cell_type'] = [classify(r.ttp_ms, r.alternative_tau_rise_ms,
                                               r.waveform_valid, r.alternative_fit_success,
                                               settings.trough_to_peak_ms, settings.tau_rise_ms)
                                      for r in units.itertuples()]
    units['initialization_label_disagreement'] = units.cell_type != units.alternative_cell_type
    bundle = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    bundle.update(waveform_time_ms=np.arange(-.8,1.6001,1/120.),
                  acg_lag_ms=np.arange(-100,101)*settings.bin_ms,
                  mouse=units.mouse.to_numpy(), cluster_id=units.cluster_id.to_numpy(),
                  brain_area=units.brain_area.to_numpy(), cell_type=units.cell_type.to_numpy(str))
    units['classified'] = units.cell_type != UNKNOWN
    units['is_interneuron'] = units.cell_type.isin([NARROW,WIDE])
    units['is_narrow_interneuron'] = units.cell_type == NARROW
    units['comparison_group'] = np.select([units.is_interneuron, units.cell_type == PYRAMIDAL],
                                         ['Interneurons', 'Others (putative pyramidal)'], UNKNOWN)
    units['fit_warning'] = (~units.fit_success | (units.fit_r2 < .5) | units.fit_bound_hit
                            | units.initialization_label_disagreement)
    units.to_csv(out/'unit_classification.csv', index=False)
    np.savez_compressed(out/'waveforms_and_autocorrelograms.npz', **bundle)
    provenance = dict(settings=asdict(settings), inputs=inputs,
                      versions=dict(python=platform.python_version(), numpy=np.__version__,
                                    scipy=scipy.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
                      references=dict(paper=PAPER, fit=FIT_SOURCE, waveform=WAVE_SOURCE, classification=CLASS_SOURCE),
                      source_checked='2026-11-27',
                      optimizer='scipy.optimize.least_squares; original starting point and bounds; analytic Jacobian',
                      adaptation='No waveform time-zero metadata; dominant-extremum orientation and full-tail rebound search. '
                                 'True elapsed TTP; no MATLAB indexing offsets. Failed wide-waveform fits remain unclassified.')
    source = Path.cwd()/'q7_petersen2021.py'
    if source.exists():
        provenance['implementation_sha256'] = sha256(source)
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    return units, bundle


# %% Mouse-paired area comparisons and descriptive class summaries
def exact_signflip(differences):
    d = np.asarray(differences, float)
    if len(d) > 22:
        raise ValueError('Exact enumeration limited to 22 mice.')
    observed, extreme = abs(d.mean()), 0
    for start in range(0, 2**len(d), 4096):
        masks = np.arange(start,min(start+4096,2**len(d)),dtype=np.uint64)
        signs = 2*((masks[:,None] >> np.arange(len(d),dtype=np.uint64)) & 1).astype(float)-1
        extreme += np.count_nonzero(abs((signs*d).mean(axis=1)) >= observed-1e-12)
    return extreme/2**len(d)


def compare_areas(units, flag, settings):
    grouped = units.groupby(['mouse','brain_area'])[flag].agg(['sum','size','mean']).reset_index()
    paired = grouped.pivot(index='mouse',columns='brain_area',values='mean').reindex(columns=[1,2,3]).dropna()
    if len(paired) < 2:
        raise ValueError('Need at least two complete mice for paired comparisons.')
    v = paired.to_numpy(float)
    indices = np.random.default_rng(settings.seed).integers(len(v), size=(settings.bootstrap_repeats,len(v)))
    boot = v[indices].mean(axis=1)
    area = pd.DataFrame(dict(brain_area=[1,2,3], mean_percent=100*v.mean(axis=0),
                             CI95_lower_percent=100*np.quantile(boot,.025,axis=0),
                             CI95_upper_percent=100*np.quantile(boot,.975,axis=0), n_mice=len(v)))
    rows = []
    for i,j in combinations(range(3),2):
        d, bd = v[:,j]-v[:,i], boot[:,j]-boot[:,i]
        rows.append(dict(contrast=f'Area {j+1} minus area {i+1}', difference_pp=100*d.mean(),
                         CI95_lower_pp=100*np.quantile(bd,.025), CI95_upper_pp=100*np.quantile(bd,.975),
                         p_exact=exact_signflip(d)))
    tests = pd.DataFrame(rows)
    order = np.argsort(tests.p_exact.to_numpy())
    adjusted = np.empty(3)
    adjusted[order] = np.minimum(1,np.maximum.accumulate(tests.p_exact.to_numpy()[order]*[3,2,1]))
    tests['p_Holm'] = adjusted
    return area, tests, grouped


def summarize(units, out, settings):
    out = Path(out)
    counts = pd.crosstab(units.brain_area, units.cell_type).reindex(columns=TYPES, fill_value=0)
    counts.to_csv(out/'class_counts_by_area.csv')
    qc = units.groupby('brain_area').agg(total_units=('cluster_id','size'),
        valid_waveforms=('waveform_valid','sum'), polarity_flipped=('polarity_flipped','sum'),
        successful_acg_fits=('fit_success','sum'), classified=('classified','sum'),
        fit_warnings=('fit_warning','sum'), initialization_disagreements=('initialization_label_disagreement','sum'))
    qc.to_csv(out/'quality_control.csv')
    features = ['ttp_ms','halfwidth_ms','tau_rise_ms','firing_rate_Hz','fit_r2']
    descriptive = []
    for scope, data in [('all', units)]+[(str(a),units[units.brain_area==a]) for a in [1,2,3]]:
        for column in ['cell_type','comparison_group']:
            for group, subset in data.groupby(column):
                row = dict(brain_area=scope, grouping=column, group=group, n_units=len(subset), n_mice=subset.mouse.nunique())
                for feature in features:
                    feature_subset = subset[subset.fit_success] if feature == 'tau_rise_ms' else subset
                    values = feature_subset[feature].dropna()
                    row.update({feature+'_median': values.median(), feature+'_q25': values.quantile(.25),
                                feature+'_q75': values.quantile(.75), feature+'_n': len(values)})
                descriptive.append(row)
    descriptive = pd.DataFrame(descriptive)
    descriptive.to_csv(out/'class_feature_summary.csv', index=False)
    tables = {}
    for name, flag in [('narrow_interneurons','is_narrow_interneuron'), ('all_interneurons','is_interneuron')]:
        # Every valid waveform resolves narrow versus non-narrow, even if its ACG
        # fails. Only the combined endpoint needs a resolved broad-cell subtype.
        eligible = units.waveform_valid if name == 'narrow_interneurons' else units.classified
        area, tests, grouped = compare_areas(units[eligible], flag, settings)
        area['denominator'] = 'valid waveforms' if name == 'narrow_interneurons' else 'classifiable units'
        area.to_csv(out/f'area_summary_{name}.csv',index=False)
        tests.to_csv(out/f'paired_comparisons_{name}.csv',index=False)
        grouped.to_csv(out/f'mouse_area_fractions_{name}.csv',index=False)
        tables[name] = (area,tests,grouped)
    sensitivity = []
    variant_labels = {
        'paper_0.450ms': units.cell_type,
        'software_0.425ms': [classify(r.ttp_ms,r.tau_rise_ms,r.waveform_valid,r.fit_success,.425,6.)
                               for r in units.itertuples()],
        'alternative_initialization': units.alternative_cell_type,
        'wide_requires_R2_at_least_0.5': [classify(r.ttp_ms,r.tau_rise_ms,r.waveform_valid,
                                                  r.fit_success and r.fit_r2 >= .5,.450,6.)
                                          for r in units.itertuples()]}
    for name, labels in variant_labels.items():
        temp = units.assign(cell_type=list(labels))
        temp['classified'] = temp.cell_type != UNKNOWN
        temp['is_interneuron'] = temp.cell_type.isin([NARROW,WIDE])
        for a, group in temp.groupby('brain_area'):
            rates = group[group.classified].groupby('mouse').is_interneuron.mean()
            sensitivity.append(dict(method=name,brain_area=a,n_classified=int(group.classified.sum()),
                                    n_mice=len(rates), mean_interneuron_percent=100*rates.mean(),
                                    n_narrow=int((group.cell_type==NARROW).sum()),
                                    n_wide=int((group.cell_type==WIDE).sum()),
                                    n_pyramidal=int((group.cell_type==PYRAMIDAL).sum()),
                                    n_unclassified=int((group.cell_type==UNKNOWN).sum())))
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(out/'classification_sensitivity.csv',index=False)
    return dict(counts=counts,qc=qc,descriptive=descriptive,sensitivity=sensitivity,areas=tables)


# %% Waveform and autocorrelogram population figures
def plot_results(units, bundle, tables, out):
    out = Path(out)
    wt, lag = bundle['waveform_time_ms'], bundle['acg_lag_ms']
    wave, rate = bundle['aligned_waveforms'], bundle['acg_rate_Hz']
    # Shape normalization is independent for each unit; no pooling of pair counts.
    peak = rate.max(axis=1)
    shape = np.divide(rate,peak[:,None],out=np.full_like(rate,np.nan),where=peak[:,None]>0)
    shape[:, len(lag)//2] = np.nan  # suppress central-bin artifacts in shape displays
    curves = []

    def draw(ax, mask, data, x, color, label, scope, kind):
        values = data[mask]
        if not len(values):
            return
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            lo, med, hi = np.nanquantile(values,[.25,.5,.75],axis=0)
        ax.fill_between(x,lo,hi,color=color,alpha=.16)
        ax.plot(x,med,color=color,lw=1.8,label=f'{label} (n={len(values)})')
        for xi,l,m,h in zip(x,lo,med,hi):
            curves.append(dict(scope=scope,group=label,kind=kind,x=xi,q25=l,median=m,q75=h,n_units=len(values)))

    fig, axes = plt.subplots(4,3,figsize=(15,14),constrained_layout=True)
    for row, area in enumerate([None,1,2,3]):
        scope = 'All areas' if area is None else f'Area {area}'
        for group in ['Interneurons','Others (putative pyramidal)']:
            mask = (units.comparison_group==group).to_numpy()
            if area is not None:
                mask &= units.brain_area.to_numpy()==area
            draw(axes[row,0],mask,wave,wt,COLORS[group],group,scope,'waveform')
            draw(axes[row,1],mask,shape,lag,COLORS[group],group,scope,'peak_normalized_ACG')
            draw(axes[row,2],mask,rate,lag,COLORS[group],group,scope,'conditional_rate_ACG_Hz')
        for col in range(3):
            axes[row,col].set_title(scope)
            axes[row,col].legend(fontsize=7)
        axes[row,0].set(xlabel='Time from trough (ms)',ylabel='Trough-normalized voltage',xlim=(-.7,1.5))
        axes[row,1].set(xlabel='Lag (ms)',ylabel='ACG / unit peak',ylim=(0,1.02))
        axes[row,2].set(xlabel='Lag (ms)',ylabel='Conditional rate (Hz)')
    fig.suptitle('Putative interneurons versus others: median and interquartile range across neurons\n'
                 'Aligned unit waveforms; unsmoothed ACGs; unclassified units shown separately in QC',fontsize=13)
    fig.savefig(out/'waveform_acg_summary.png',dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for label in [NARROW,WIDE,PYRAMIDAL]:
        mask = (units.cell_type==label).to_numpy()
        draw(axes[0],mask,wave,wt,COLORS[label],label,'All areas, subtypes','waveform')
        draw(axes[1],mask,shape,lag,COLORS[label],label,'All areas, subtypes','peak_normalized_ACG')
        draw(axes[2],mask,rate,lag,COLORS[label],label,'All areas, subtypes','conditional_rate_ACG_Hz')
    axes[0].set(xlabel='Time from trough (ms)',ylabel='Trough-normalized voltage',xlim=(-.7,1.5))
    axes[1].set(xlabel='Lag (ms)',ylabel='ACG / unit peak')
    axes[2].set(xlabel='Lag (ms)',ylabel='Conditional rate (Hz)')
    for ax in axes:
        ax.legend(fontsize=7)
    fig.savefig(out/'subtype_waveform_acg_summary.png',dpi=170)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(out/'population_curves.csv',index=False)

    fig, axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for label in TYPES:
        subset = units[units.cell_type==label]
        axes[0].scatter(subset.ttp_ms,subset.tau_rise_ms,s=12,alpha=.55,c=COLORS[label],label=label)
    axes[0].axvline(.45,c='k',ls='--',lw=1)
    axes[0].axhline(6,c='k',ls='--',lw=1)
    axes[0].set(xlabel='Trough-to-peak (ms)',ylabel='Fitted ACG rise time (ms)',ylim=(0,51))
    axes[0].legend(fontsize=7)
    counts = tables['counts']
    bottom = np.zeros(3)
    for label in TYPES:
        vals = counts.reindex([1,2,3])[label].to_numpy()
        axes[1].bar([1,2,3],vals,bottom=bottom,color=COLORS[label],label=label)
        bottom += vals
    axes[1].set(xlabel='Brain area',ylabel='Recorded units',xticks=[1,2,3])
    axes[1].legend(fontsize=7)
    for name, offset, color in [('narrow_interneurons',-.07,COLORS[NARROW]),
                                 ('all_interneurons',.07,COLORS[WIDE])]:
        area = tables['areas'][name][0]
        axes[2].errorbar(area.brain_area+offset,area.mean_percent,
                        yerr=[area.mean_percent-area.CI95_lower_percent,
                              area.CI95_upper_percent-area.mean_percent],fmt='o',capsize=4,
                        color=color,label=name.replace('_',' '))
    axes[2].set(xlabel='Brain area',ylabel='Percent of eligible units (see endpoint denominators)',xticks=[1,2,3],ylim=(0,100))
    axes[2].legend(fontsize=8)
    fig.savefig(out/'classification_and_area_fractions.png',dpi=170)
    plt.close(fig)

    # Deterministic examples nearest each subtype's median TTP and tau, not best R2.
    fig, axes = plt.subplots(3,2,figsize=(11,10),constrained_layout=True)
    examples = []
    for row,label in enumerate([NARROW,WIDE,PYRAMIDAL]):
        sub = units[(units.cell_type==label)&units.fit_success]
        if sub.empty:
            continue
        vals = sub[['ttp_ms','tau_rise_ms']]
        scale = (vals.quantile(.75)-vals.quantile(.25)).clip(lower=.01)
        idx = (((vals-vals.median())/scale)**2).sum(axis=1).idxmin()
        unit = units.loc[idx]
        axes[row,0].plot(wt,wave[idx],c=COLORS[label])
        axes[row,0].set(xlabel='Time from trough (ms)',ylabel='Normalized voltage',xlim=(-.7,1.5),
                        title=f'{label}: mouse {unit.mouse}, cluster {unit.cluster_id}\nTTP {unit.ttp_ms:.3f} ms')
        axes[row,1].plot(lag,rate[idx],c=COLORS[label],label='Observed ACG')
        positive = bundle['fitted_positive_acg_Hz'][idx]
        axes[row,1].plot(lag[101:],positive,c='k',ls='--',label='Triple-exponential fit')
        axes[row,1].set(xlabel='Lag (ms)',ylabel='Conditional rate (Hz)',
                        title=f'Rise {unit.tau_rise_ms:.2f} ms; R² {unit.fit_r2:.2f}')
        axes[row,1].legend(fontsize=8)
        examples.append(dict(cell_type=label,mouse=int(unit.mouse),cluster_id=int(unit.cluster_id)))
    fig.savefig(out/'representative_neurons.png',dpi=160)
    plt.close(fig)
    pd.DataFrame(examples).to_csv(out/'representative_neurons.csv',index=False)


# %% Save the analysis report
def write_report(units, tables, out, settings):
    out = Path(out)
    def md(table):
        return table.to_markdown(index=True,floatfmt='.3f')
    pooled = units.cell_type.value_counts().reindex(TYPES,fill_value=0)
    primary = tables['areas']['narrow_interneurons']
    combined = tables['areas']['all_interneurons']
    report = f'''# Q7: Petersen et al. (2021) classification

Python adaptation of [Petersen et al., Neuron 2021]({PAPER}),
section **Putative cell-type characterization**, Figure 5 and Supplementary Figure 7.

## Rules and implementation

- Narrow interneuron (putative FS candidate): TTP <= {settings.trough_to_peak_ms:.3f} ms.
- Wide interneuron: TTP > {settings.trough_to_peak_ms:.3f} ms and fitted ACG tau_rise > {settings.tau_rise_ms:g} ms.
- Others / putative pyramidal: TTP > {settings.trough_to_peak_ms:.3f} ms and tau_rise <= {settings.tau_rise_ms:g} ms.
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

{len(units)} units from {units.mouse.nunique()} mice. Pooled subtype counts:

{pooled.to_frame('n_units').to_markdown()}

{md(tables['qc'])}

{md(tables['counts'])}

{int(units.initialization_label_disagreement.sum())} units change label with a second
initialization. {int((units.fit_success & (units.fit_r2 < .5)).sum())} converged fits have R² < 0.5;
{int(units.fit_bound_hit.sum())} fits touch a parameter bound. Fit diagnostics and all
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

{md(primary[0])}

{md(primary[1])}

## Area comparison: all putative interneurons (narrow + wide)

{md(combined[0])}

{md(combined[1])}

Narrow-only fractions use all valid-waveform units as denominator: a broad waveform
is known to be non-narrow even when its ACG fit fails. Combined-interneuron fractions
use classifiable recorded units as denominator within each mouse and area.
Only complete mouse triplets enter area inference. Mice receive equal weight;
{settings.bootstrap_repeats:,} paired mouse bootstrap replicates give pointwise 95% CIs.
Exact paired sign-flip tests assume independent mice and sign-symmetric differences
under the null. Holm correction covers the three area contrasts separately for each
endpoint (narrow and combined); the two endpoint families are not jointly corrected.
Classifier uncertainty is not included. These are recorded-unit fractions, not anatomical density.
Firing rates in descriptive tables use each mouse's observed global spike-time span;
that approximation is not used in the classification rules.

## Sensitivity

{md(tables['sensitivity'])}

Unclassified counts and denominators can change between sensitivities; compare these
alongside percentages. Thresholds were developed on hippocampal/visual-cortex data;
brain areas here are anonymized, so transfer validity cannot be established.

## Reproduction and sources

Run all cells of Q7_Petersen2021.ipynb, or run q7_petersen2021.py. Per-mouse checkpoints
are reused only when raw-input SHA256 hashes and settings match. The notebook embeds
all implementation code. provenance.json records raw-input hashes, settings, versions
and source URLs. Original Q7 files and earlier result directories are preserved.

- [Petersen et al. (2021), CellExplorer]({PAPER})
- [ACG equation, original initial point and bounds]({FIT_SOURCE})
- [Waveform metric implementation]({WAVE_SOURCE})
- [Software classification rules (0.425-ms default, unlike paper)]({CLASS_SOURCE})
- [ACG fitting documentation](https://cellexplorer.org/pipeline/acg-fit/)

Source code/documentation inspected 2026-11-27. This Python implementation follows the
published rules with the explicit adaptations above; it has not been numerically
cross-validated against MATLAB CellExplorer on these raw inputs.
'''
    (out/'report.md').write_text(report,encoding='utf-8')
    return report


# %% Command-line entry point (not embedded in the notebook)
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset'))
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'q7_results_petersen2021')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--recompute',action='store_true')
    args = parser.parse_args()
    settings = Settings(workers=args.workers)
    units,bundle = run_analysis(args.data,args.out,settings,args.recompute)
    tables = summarize(units,args.out,settings)
    plot_results(units,bundle,tables,args.out)
    write_report(units,tables,args.out,settings)
    print(tables['counts'].to_string())
    print(f'Results: {args.out.resolve()}')
