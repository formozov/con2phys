"""Build the self-contained classical Q10 notebook in final/ (optionally execute)."""
from pathlib import Path
import argparse

import nbformat as nbf


SETUP = r'''from pathlib import Path
from datetime import datetime
from itertools import combinations
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
import statsmodels
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits
from IPython.display import display, Markdown

DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
NOTEBOOK_DIR = Path.cwd() / 'final' if (Path.cwd() / 'final').is_dir() else Path.cwd()
OUT = NOTEBOOK_DIR / 'q10_classical_results' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
AREAS = (1, 2, 3)
SEED = 10
ALPHA = 0.05
N_BOOT = 5000
N_BOOT_SENSITIVITY = 2000
N_PERMUTATIONS = 9999
MIN_VALID_FRACTION = 0.8
MIN_TRIALS = 30
MIN_RATE_HZ = 1.0
MIN_SPIKES = 50
TAU_BOUNDS_MS = (5.0, 2000.0)
MIN_R2 = 0.5
CONFIGS = {
    'primary_25ms': dict(window_s=0.5, bin_s=0.025, fit_start_ms=25, max_lag_ms=400),
    'fit_from_50ms': dict(window_s=0.5, bin_s=0.025, fit_start_ms=50, max_lag_ms=400),
    'fit_from_100ms': dict(window_s=0.5, bin_s=0.025, fit_start_ms=100, max_lag_ms=400),
    'bins_50ms': dict(window_s=0.5, bin_s=0.050, fit_start_ms=50, max_lag_ms=400),
    'baseline_1s': dict(window_s=1.0, bin_s=0.025, fit_start_ms=25, max_lag_ms=800),
}
assert DATA.is_dir(), f'Dataset not found: {DATA}'
OUT.mkdir(parents=True, exist_ok=False)
print('Results:', OUT.resolve())
print('Primary lag grid (ms):', np.arange(25, 401, 25))
'''

DATA_FUNCTIONS = r'''def discover_recordings(data):
    files = list(data.glob('*/spikes.npy')) + list(data.glob('*/*/spikes.npy'))
    folders = sorted({p.parent.resolve() for p in files if p.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    if not folders:
        raise ValueError('No numeric recording folders found')
    selected = []
    for rec in sorted({int(p.name) for p in folders}):
        candidates = [p for p in folders if int(p.name) == rec]
        # Prefer the original rec/rec layout when duplicate copies are identical.
        chosen = max(candidates, key=lambda p: (len(p.parts), str(p)))
        for other in candidates:
            if other == chosen:
                continue
            names = ('spikes.npy', 'clusters.npy', 'brain_area.npy', 'trial_data.csv')
            if any(file_sha256(chosen / name) != file_sha256(other / name) for name in names):
                raise ValueError(f'Conflicting duplicate inputs for recording {rec}: {chosen}, {other}')
            print(f'Identical duplicate recording {rec} verified; using {chosen}', flush=True)
        selected.append(chosen)
    return selected


def load_recording(folder):
    times = np.asarray(np.load(folder / 'spikes.npy'), dtype=float).ravel()
    clusters = np.load(folder / 'clusters.npy').ravel()
    # Pickled metadata is used only from this trusted local dataset.
    meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
    ids = np.asarray(meta['cluster_id']).ravel()
    areas = np.asarray(meta['brain_area']).ravel()
    if (not len(times) or len(times) != len(clusters) or not np.isfinite(times).all()
            or len(ids) != len(areas) or len(np.unique(ids)) != len(ids)
            or not np.isin(clusters, ids).all() or not np.isin(areas, AREAS).all()):
        raise ValueError('Invalid spike arrays or cluster/area metadata')
    order = np.argsort(clusters, kind='stable')
    grouped_ids, grouped_times = clusters[order], times[order]
    trains = [np.sort(grouped_times[np.searchsorted(grouped_ids, cid, side='left'):
                                   np.searchsorted(grouped_ids, cid, side='right')]) for cid in ids]
    return times, ids, areas, trains, pd.read_csv(folder / 'trial_data.csv')


def baseline_trials(trials, spike_min, spike_max, window):
    columns = ['trial_start', 'stim_start', 'outcome', 'trial_end']
    v = trials[columns].to_numpy(dtype=float)
    reasons = np.full(len(v), 'ok', dtype=object)
    def reject(mask, reason):
        reasons[(reasons == 'ok') & mask] = reason
    reject(~np.isfinite(v).all(axis=1), 'nonfinite_event')
    reject(~((v[:, 0] < v[:, 1]) & (v[:, 1] <= v[:, 2]) & (v[:, 2] < v[:, 3])),
           'invalid_event_order')
    reject(trials.stim_start.duplicated().to_numpy(), 'duplicate_stimulus')
    starts, ends = v[:, 1] - window, v[:, 1]
    reject(starts < v[:, 0] - 1e-9, 'short_foreperiod')
    reject((starts < spike_min) | (ends > spike_max), 'outside_observed_spike_span')
    last_end = -np.inf
    for i in np.argsort(starts):
        if reasons[i] == 'ok':
            if starts[i] < last_end - 1e-9:
                reasons[i] = 'overlapping_baseline'
            else:
                last_end = ends[i]
    qc = pd.DataFrame(dict(trial_row=np.arange(len(v)), baseline_start_s=starts,
                           baseline_end_s=ends, status=reasons))
    return starts[reasons == 'ok'], qc


def bin_trials(trains, starts, window, dt):
    n_bins = int(round(window / dt))
    if not np.isclose(n_bins * dt, window):
        raise ValueError('Baseline window must contain an integer number of bins')
    edges = starts[:, None] + np.arange(n_bins + 1)[None, :] * dt
    return np.stack([np.diff(np.searchsorted(train, edges, side='left'), axis=1)
                     for train in trains], axis=2).astype(float)


def lag_autocorrelation(counts, max_steps):
    """Across-trial Pearson correlations; mean equal-lag pairs for each neuron."""
    x = np.asarray(counts, dtype=float)
    if x.ndim != 3 or x.shape[0] < 3 or not 1 <= max_steps < x.shape[1]:
        raise ValueError('Need >=3 trials and positive lags shorter than the baseline')
    centered = x - x.mean(axis=0, keepdims=True)
    norm = np.sqrt(np.sum(centered**2, axis=0))
    z = np.divide(centered, norm[None], out=np.full_like(x, np.nan), where=norm[None] > 0)
    curves, pair_counts = [], []
    for k in range(1, max_steps + 1):
        correlations = np.sum(z[:, :-k] * z[:, k:], axis=0)
        n = np.isfinite(correlations).sum(axis=0)
        curves.append(np.divide(np.nansum(correlations, axis=0), n,
                                out=np.full(x.shape[-1], np.nan), where=n > 0))
        pair_counts.append(n)
    return np.asarray(curves).T, np.asarray(pair_counts).T


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def extract_classical(data, out):
    curves, unit_rows, trial_rows, recording_rows, manifest = [], [], [], [], []
    # Reuse ACFs for variants that change only the first fitted lag.
    extraction_configs = {k: CONFIGS[k] for k in ('primary_25ms', 'bins_50ms', 'baseline_1s')}
    for folder in discover_recordings(data):
        rec = int(folder.name)
        for name in ('spikes.npy', 'clusters.npy', 'brain_area.npy', 'trial_data.csv'):
            path = folder / name
            manifest.append(dict(recording=rec, file=str(path), bytes=path.stat().st_size,
                                 sha256=file_sha256(path)))
        times, ids, areas, trains, trials = load_recording(folder)
        for variant, cfg in extraction_configs.items():
            starts, qc = baseline_trials(trials, times.min(), times.max(), cfg['window_s'])
            qc['recording'], qc['variant'] = rec, variant
            trial_rows.extend(qc.to_dict('records'))
            if len(starts) < MIN_TRIALS:
                for area in AREAS:
                    recording_rows.append(dict(variant=variant, recording=rec, brain_area=area,
                        n_trials=len(starts), n_units=int((areas == area).sum()), n_eligible=0,
                        status='too_few_trials'))
                continue
            counts = bin_trials(trains, starts, cfg['window_s'], cfg['bin_s'])
            steps = int(round(cfg['max_lag_ms'] / (1000 * cfg['bin_s'])))
            lags = np.arange(1, steps + 1) * (1000 * cfg['bin_s'])
            for area in AREAS:
                mask = areas == area
                x = counts[:, :, mask]
                total = x.sum(axis=(0, 1))
                rate = total / (len(starts) * cfg['window_s'])
                variable = (x.var(axis=0) > 0).all(axis=0)
                eligible = (total >= MIN_SPIKES) & (rate >= MIN_RATE_HZ) & variable
                for cid, n, hz, var, keep in zip(ids[mask], total, rate, variable, eligible):
                    unit_rows.append(dict(variant=variant, recording=rec, brain_area=area,
                        cluster_id=int(cid), n_spikes=int(n), rate_hz=hz,
                        all_bins_variable=bool(var), eligible=bool(keep)))
                recording_rows.append(dict(variant=variant, recording=rec, brain_area=area,
                    n_trials=len(starts), n_units=int(mask.sum()), n_eligible=int(eligible.sum()),
                    status='ok' if eligible.any() else 'no_eligible_units'))
                if not eligible.any():
                    continue
                acf, n_pairs = lag_autocorrelation(x[:, :, eligible], steps)
                for lag, values, pairs in zip(lags, acf.T, n_pairs.T):
                    curves.append(dict(variant=variant, recording=rec, brain_area=area,
                        lag_ms=lag, acf=float(values.mean()), n_units=int(eligible.sum()),
                        n_bin_pairs=int(pairs.min())))
        print(f'Classical ACF complete: recording {rec}', flush=True)
    frame = pd.DataFrame(curves)
    if frame.empty:
        raise ValueError('No usable baseline ACFs')
    for variant in ('fit_from_50ms', 'fit_from_100ms'):
        copied = frame[frame.variant == 'primary_25ms'].copy()
        copied['variant'] = variant
        frame = pd.concat([frame, copied], ignore_index=True)
    frame.to_csv(out / 'recording_acf.csv', index=False)
    for name, records in [('unit_qc', unit_rows), ('trial_qc', trial_rows),
                          ('recording_qc', recording_rows), ('input_manifest', manifest)]:
        pd.DataFrame(records).to_csv(out / f'{name}.csv', index=False)
    return frame
'''

FIT_FUNCTIONS = r'''def exponential(t, amplitude, tau_ms, offset):
    return amplitude * np.exp(-np.asarray(t) / tau_ms) + offset


def fit_decay(lags, acf, start=25, stop=400):
    """Profile positive A and free C; optimize tau for R(t)=A exp(-t/tau)+C."""
    lag, y = np.asarray(lags, dtype=float), np.asarray(acf, dtype=float)
    use = np.isfinite(y) & np.isfinite(lag) & (lag >= start) & (lag <= stop)
    x, y = lag[use], y[use]
    empty = dict(tau_ms=np.nan, tau_raw_ms=np.nan, amplitude=np.nan, offset=np.nan,
                 r2=np.nan, accepted=False, reason='insufficient_lags', n_lags=len(x))
    if len(x) < 5:
        return empty
    centered = y - y.mean()
    sst = centered @ centered
    if sst < 1e-16:
        return {**empty, 'reason': 'flat_acf'}
    lo, hi = TAU_BOUNDS_MS
    grid = np.linspace(np.log(lo), np.log(hi), 240)
    def profile(log_tau):
        e = np.exp(-x[None, :] / np.exp(np.atleast_1d(log_tau))[:, None])
        ec = e - e.mean(axis=1, keepdims=True)
        amplitude = np.maximum((ec @ centered) / np.maximum((ec**2).sum(axis=1), 1e-30), 0)
        offset = y.mean() - amplitude * e.mean(axis=1)
        error = ((amplitude[:, None] * e + offset[:, None] - y)**2).sum(axis=1)
        return error, amplitude, offset
    errors, _, _ = profile(grid)
    i = int(errors.argmin())
    best = grid[i]
    if 0 < i < len(grid) - 1:
        best = minimize_scalar(lambda z: profile(z)[0][0], bounds=(grid[i-1], grid[i+1]),
                               method='bounded', options={'xatol': 1e-8}).x
    error, amplitude, offset = profile(best)
    tau, a, c = float(np.exp(best)), float(amplitude[0]), float(offset[0])
    r2 = float(1 - error[0] / sst)
    if tau <= lo * 1.01 or tau >= hi * 0.99:
        reason = 'tau_boundary'
    elif a <= 1e-6:
        reason = 'nonpositive_amplitude'
    elif a > 2 or abs(c) > 1:
        reason = 'implausible_parameters'
    elif r2 < MIN_R2:
        reason = 'poor_fit_R2'
    else:
        reason = 'ok'
    return dict(tau_ms=tau if reason == 'ok' else np.nan, tau_raw_ms=tau,
                amplitude=a, offset=c, r2=r2, accepted=reason == 'ok', reason=reason, n_lags=len(x))


def complete_curves(frame):
    """Use the same complete recording cohort in every area, before fit QC."""
    if frame.duplicated(['recording', 'brain_area', 'lag_ms']).any():
        raise ValueError('Duplicate recording/area/lag measurement')
    if np.isinf(frame.acf.to_numpy()).any():
        raise ValueError('Infinite autocorrelations are invalid')
    lags = np.sort(frame.lag_ms.unique())
    recordings = np.sort(frame.recording.unique())
    matrices = [frame[frame.brain_area == area].pivot(index='recording', columns='lag_ms', values='acf')
                .reindex(index=recordings, columns=lags).to_numpy() for area in AREAS]
    values = np.stack(matrices, axis=1)
    complete = np.isfinite(values).all(axis=(1, 2))
    cohort = pd.DataFrame(dict(recording=recordings, included=complete))
    if complete.sum() < 3:
        raise ValueError('Need at least three complete independent recordings')
    return lags, values[complete], cohort
'''

STATISTICS = r'''def paired_curve_permutation(values, lags, i, j, cfg, n_resamples=9999, seed=10):
    """Swap entire area curves within recordings and refit both pooled decays.

    Tests area-label exchangeability with the tau difference as statistic.
    All finite constrained fits enter the null, including boundary fits;
    failed null fits are never silently discarded or resampled.
    """
    n = len(values)
    if n < 3 or not np.isfinite(values).all():
        raise ValueError('Need finite curves from >=3 paired recordings')
    def tau(curve):
        return fit_decay(lags, curve, cfg['fit_start_ms'], cfg['max_lag_ms'])['tau_raw_ms']
    a, b = values[:, i], values[:, j]
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    observed = tau(mean_b) - tau(mean_a)
    exact = n <= 12
    total = 2**n if exact else n_resamples
    if not isinstance(total, (int, np.integer)) or total < 1:
        raise ValueError('n_resamples must be a positive integer')
    rng = np.random.default_rng(seed)
    exceedances, undefined = 0, 0
    for k in range(total):
        swaps = (((k >> np.arange(n)) & 1) if exact else rng.integers(0, 2, n)).astype(bool)
        shift = (swaps[:, None] * (b - a)).mean(axis=0)
        statistic = tau(mean_b - shift) - tau(mean_a + shift)
        if not np.isfinite(statistic):
            undefined += 1
        elif abs(statistic) >= abs(observed) - 1e-10:
            exceedances += 1
    if undefined or not np.isfinite(observed):
        p_value = np.nan
    else:
        p_value = exceedances / total if exact else (exceedances + 1) / (total + 1)
    return dict(p_raw=p_value, n_permutations=total, exact=exact,
                undefined_permutations=undefined)


def holm_with_unestimable(comparisons, alpha=0.05):
    """Keep the full three-hypothesis family; unestimable tests use p=1 internally."""
    result = comparisons.copy()
    valid = np.isfinite(result.p_raw)
    reject, adjusted, _, _ = multipletests(result.p_raw.fillna(1.0), alpha=alpha, method='holm')
    result['p_holm'] = np.where(valid, adjusted, np.nan)
    result['significant_holm'] = reject & valid
    return result


def analyze_variant(frame, cfg, n_boot=5000, n_permutations=9999, seed=10):
    lags, values, cohort = complete_curves(frame)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values.mean(axis=0)  # equal neurons within recording, equal recordings across areas
    boot_curves = values[indices].mean(axis=1)
    draws = np.full((n_boot, len(AREAS)), np.nan)
    summaries, pooled, recording_fits = [], [], []
    for j, area in enumerate(AREAS):
        point = fit_decay(lags, means[j], cfg['fit_start_ms'], cfg['max_lag_ms'])
        for k in range(n_boot):
            draws[k, j] = fit_decay(lags, boot_curves[k, j], cfg['fit_start_ms'], cfg['max_lag_ms'])['tau_ms']
        valid = np.isfinite(draws[:, j])
        reliable = point['accepted'] and valid.mean() >= MIN_VALID_FRACTION
        ci = np.quantile(draws[valid, j], [.025, .975]) if reliable else [np.nan, np.nan]
        summaries.append(dict(brain_area=area, n_recordings=len(values), ci_low_ms=ci[0], ci_high_ms=ci[1],
            bootstrap_valid_fraction=valid.mean(), reliable=reliable, **point))
        for lag_index, lag in enumerate(lags):
            pooled.append(dict(brain_area=area, lag_ms=lag, acf=means[j, lag_index],
                acf_ci_low=np.quantile(boot_curves[:, j, lag_index], .025),
                acf_ci_high=np.quantile(boot_curves[:, j, lag_index], .975),
                fitted=exponential(lag, point['amplitude'], point['tau_raw_ms'], point['offset']),
                used_in_fit=cfg['fit_start_ms'] <= lag <= cfg['max_lag_ms']))
        for rec, curve in zip(cohort.loc[cohort.included, 'recording'], values[:, j]):
            recording_fits.append(dict(recording=rec, brain_area=area,
                **fit_decay(lags, curve, cfg['fit_start_ms'], cfg['max_lag_ms'])))
    comparisons = []
    for i, j in combinations(range(len(AREAS)), 2):
        valid = np.isfinite(draws[:, i]) & np.isfinite(draws[:, j])
        reliable = summaries[i]['reliable'] and summaries[j]['reliable'] and valid.mean() >= MIN_VALID_FRACTION
        difference = summaries[j]['tau_ms'] - summaries[i]['tau_ms']
        ci = np.quantile(draws[valid, j] - draws[valid, i], [.025, .975]) if reliable else [np.nan, np.nan]
        test = (paired_curve_permutation(values, lags, i, j, cfg, n_permutations, seed + 100*i + j)
                if reliable else dict(p_raw=np.nan, n_permutations=0, exact=False, undefined_permutations=0))
        comparisons.append(dict(area_a=AREAS[i], area_b=AREAS[j],
            contrast=f'Area {AREAS[j]} minus area {AREAS[i]}', n_recordings=len(values),
            difference_ms=difference, ci_low_ms=ci[0], ci_high_ms=ci[1],
            bootstrap_valid_fraction=valid.mean(), test_status='ok' if reliable else 'unreliable_decay_fit', **test))
    comparisons = holm_with_unestimable(pd.DataFrame(comparisons), ALPHA)
    return (pd.DataFrame(summaries), comparisons, pd.DataFrame(pooled), cohort,
            pd.DataFrame(recording_fits), pd.DataFrame(draws, columns=AREAS))


def answer_text(summary, comparisons):
    valid = summary[summary.reliable & summary.tau_ms.notna()]
    if valid.empty:
        return 'No area has a sufficiently reliable classical timescale estimate.'
    best = valid.loc[valid.tau_ms.idxmin()]
    winner = int(best.brain_area)
    text = f'Area {winner} has the shortest reliable point estimate: tau = {best.tau_ms:.2f} ms.'
    usable = comparisons[(comparisons.area_a == winner) | (comparisons.area_b == winner)]
    supported = (len(valid) == len(AREAS) and len(usable) == len(AREAS)-1
                 and usable.significant_holm.all())
    for row in usable.itertuples():
        supported &= bool(row.difference_ms > 0 if row.area_a == winner else row.difference_ms < 0)
    if supported:
        text += ' Holm-adjusted paired tests support it being shorter than both alternatives.'
    else:
        text += ' The analysis does not establish a uniquely shortest area across all three areas.'
    failed = summary.loc[~summary.reliable, 'brain_area'].astype(str).tolist()
    if failed:
        text += ' Reliable decay estimates are unavailable for area(s) ' + ', '.join(failed) + '.'
    return text
'''

EXTRACT = r'''# All estimates below are recomputed from the raw spike/trial files.
with threadpool_limits(limits=1):
    recording_acf = extract_classical(DATA, OUT)
recording_qc = pd.read_csv(OUT / 'recording_qc.csv')
trial_qc = pd.read_csv(OUT / 'trial_qc.csv')
display(recording_qc.groupby(['variant', 'brain_area']).agg(
    recordings=('recording', 'nunique'), recorded_units=('n_units', 'sum'),
    eligible_units=('n_eligible', 'sum'), min_trials=('n_trials', 'min'), max_trials=('n_trials', 'max')))
display(trial_qc.groupby(['variant', 'status']).size().rename('trial_rows').to_frame())
'''

ANALYZE = r'''tables = {key: [] for key in ('area_summary', 'paired_comparisons', 'pooled_acf', 'cohort', 'recording_fits', 'bootstrap_tau')}
with threadpool_limits(limits=1):
    for variant, cfg in CONFIGS.items():
        print(f'Analyzing {variant} ...', flush=True)
        n_boot = N_BOOT if variant == 'primary_25ms' else N_BOOT_SENSITIVITY
        results = analyze_variant(recording_acf[recording_acf.variant == variant], cfg,
                                  n_boot=n_boot, n_permutations=N_PERMUTATIONS, seed=SEED)
        for name, table in zip(tables, results):
            table = table.copy()
            table['variant'] = variant
            tables[name].append(table)
        print(answer_text(results[0], results[1]), flush=True)
for name, frames in tables.items():
    tables[name] = pd.concat(frames, ignore_index=True)
    tables[name].to_csv(OUT / f'{name}.csv', index=False)
summary = tables['area_summary'].query("variant == 'primary_25ms'").copy()
comparisons = tables['paired_comparisons'].query("variant == 'primary_25ms'").copy()
answer = answer_text(summary, comparisons)
display(Markdown('**' + answer + '**'))
display(summary[['brain_area', 'n_recordings', 'tau_ms', 'ci_low_ms', 'ci_high_ms',
                 'r2', 'reason', 'bootstrap_valid_fraction', 'reliable']])
display(comparisons[['contrast', 'n_recordings', 'difference_ms', 'ci_low_ms', 'ci_high_ms',
                     'p_raw', 'p_holm', 'significant_holm', 'test_status']])
'''

PLOTS = r'''colors = {1: '#3575b5', 2: '#dd8132', 3: '#459960'}
curves = tables['pooled_acf'].query("variant == 'primary_25ms'")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True, sharex=True)
for ax, area in zip(axes, AREAS):
    g = curves[curves.brain_area == area]
    fit = summary.set_index('brain_area').loc[area]
    ax.fill_between(g.lag_ms, g.acf_ci_low, g.acf_ci_high, color=colors[area], alpha=.18,
                    label='Pointwise recording-bootstrap 95% CI')
    ax.plot(g.lag_ms, g.acf, 'o', color=colors[area], ms=4, label='Mean neuronal ACF')
    ax.plot(g.lag_ms, g.fitted, '--', color='black', label='Exponential + offset')
    title = f'Area {area}: tau = {fit.tau_ms:.1f} ms' if fit.accepted else f'Area {area}: no valid decay estimate'
    ax.set(title=title + f'\nR² = {fit.r2:.3f}; {fit.reason}', xlabel='Lag t (ms)', ylabel='Spike-count autocorrelation')
    ax.axhline(0, color='gray', lw=.6)
    ax.grid(alpha=.15)
axes[0].legend(fontsize=7)
fig.savefig(OUT / 'classical_autocorrelations.png', dpi=180)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for row in summary.itertuples():
    if row.reliable:
        axes[0].vlines(row.brain_area, row.ci_low_ms, row.ci_high_ms, color=colors[row.brain_area], lw=2)
        axes[0].scatter(row.brain_area, row.tau_ms, color=colors[row.brain_area], s=60)
    else:
        axes[0].text(row.brain_area, .15, 'Not estimable', transform=axes[0].get_xaxis_transform(),
                     ha='center', color=colors[row.brain_area])
axes[0].set(xlim=(.5, 3.5), xticks=AREAS, xlabel='Brain area', ylabel='Intrinsic timescale tau (ms)',
            title='Pooled classical estimates; pointwise 95% CIs')
for k, row in enumerate(comparisons.itertuples()):
    if np.isfinite(row.ci_low_ms):
        axes[1].hlines(k, row.ci_low_ms, row.ci_high_ms, color='#3575b5', lw=2)
        axes[1].scatter(row.difference_ms, k, color='#3575b5')
        axes[1].annotate(f'Holm p = {row.p_holm:.4g}', (row.difference_ms, k), xytext=(0, 11),
                         textcoords='offset points', ha='center', fontsize=9)
    else:
        axes[1].text(.05, k, 'Not estimable: unreliable decay fit',
                     transform=axes[1].get_yaxis_transform(), fontsize=9)
axes[1].axvline(0, color='black', lw=.8, ls=':')
axes[1].set(yticks=range(3), yticklabels=comparisons.contrast, ylim=(-.5, 2.6),
            xlabel='Paired difference in pooled tau (ms)', title='Paired bootstrap intervals; Holm-adjusted tests')
fig.savefig(OUT / 'classical_timescale_statistics.png', dpi=180)
plt.show()
'''

SENSITIVITY_REPORT = r'''sensitivity = tables['area_summary'].merge(
    pd.DataFrame.from_dict(CONFIGS, orient='index').rename_axis('variant').reset_index(), on='variant')
display(sensitivity[['variant', 'brain_area', 'n_recordings', 'fit_start_ms', 'bin_s',
                     'tau_ms', 'ci_low_ms', 'ci_high_ms', 'reason', 'bootstrap_valid_fraction']])
display(tables['paired_comparisons'][['variant', 'contrast', 'difference_ms', 'p_raw', 'p_holm', 'test_status']])
rank_rows = []
for variant, group in tables['area_summary'].groupby('variant', sort=False):
    local = tables['paired_comparisons'][tables['paired_comparisons'].variant == variant]
    rank_rows.append(dict(variant=variant, answer=answer_text(group, local)))
rankings = pd.DataFrame(rank_rows)
rankings.to_csv(OUT / 'area_rankings.csv', index=False)
display(rankings)

report = ('Q10: Classical intrinsic timescale\n\n' + answer + '\n\n'
          'Primary: 500 ms baseline; 25 ms bins; fitted lags 25, 50, ..., 400 ms.\n'
          'Equal neurons within recording, equal complete recordings across areas.\n'
          'Units: tau and lag in milliseconds.\n'
          'Paired recording-bootstrap CIs and paired full-curve label-permutation tests.\n'
          'Holm correction retains the three-contrast family; unestimable hypotheses use p=1 internally.\n'
          'Boundary and poor fits are not valid timescale estimates.\n\n'
          + summary.to_string(index=False) + '\n\n' + comparisons.to_string(index=False)
          + '\n\nExploratory sensitivity analyses (separate Holm family per variant):\n'
          + sensitivity.to_string(index=False) + '\n\n' + rankings.to_string(index=False))
(OUT / 'report.txt').write_text(report, encoding='utf-8')
provenance = dict(dataset=str(DATA), configs=CONFIGS, seed=SEED, n_boot=N_BOOT,
    n_boot_sensitivity=N_BOOT_SENSITIVITY, n_permutations=N_PERMUTATIONS, alpha=ALPHA,
    min_valid_bootstrap_fraction=MIN_VALID_FRACTION, min_trials=MIN_TRIALS,
    min_rate_hz=MIN_RATE_HZ, min_spikes=MIN_SPIKES, tau_bounds_ms=TAU_BOUNDS_MS, min_r2=MIN_R2,
    pooling='equal neurons within recording; equal complete recordings across areas',
    statistics='paired recording bootstrap; paired full-curve area-label permutation; Holm across 3 contrasts',
    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
    scipy=scipy.__version__, statsmodels=statsmodels.__version__)
(OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print('Saved notebook results:', OUT.resolve())
'''


def build(execute=False):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
    nb.cells = [
        md(r'''# Q10: Classical intrinsic neuronal timescale

Which area has the shortest intrinsic timescale during baseline activity?

This notebook implements only the classical across-trial spike-count autocorrelation and exponential-decay method. It is self-contained and recomputes estimates from raw spikes and trial events. Area IDs 1, 2, and 3 are retained from the dataset. Timescales and lags are in **milliseconds**.

The primary analysis uses **25 ms bins and t = 25, 50, 75, 100, 125, …, 400 ms**. These 16 lag values come from the final 500 ms before stimulus onset. Keeping the maximum lag at 400 ms leaves at least four bin pairs per lag. Finer lag spacing adds curve measurements; lags are correlated and do not increase the number of independent animals.

Method reference: [Murray et al. (2014), *A hierarchy of intrinsic timescales across primate cortex*](https://doi.org/10.1038/nn.3862). The 25 ms bins, fixed fit starts, equal-recording pooling, and fit-QC thresholds below are explicit adaptations for this dataset.'''),
        md('''## Configuration

Run all cells. Change `DATA` if needed. Each execution creates a fresh timestamped folder under `final/q10_classical_results/`. Requirements: NumPy, pandas, SciPy, statsmodels, Matplotlib, threadpoolctl, and IPython. Each numeric recording ID is treated as an independent animal; that assumption must match the experimental design.'''),
        code(SETUP, id='q10-classical-setup'),
        md(r'''## Classical autocorrelation

For each neuron and pair of baseline bins, calculate Pearson correlation **across trials**, then average bin pairs with the same lag:

$$R_n(i,j)=\mathrm{corr}_{r}(N_{n,r,i},N_{n,r,j}),\qquad R_n(k)=\langle R_n(i,i+k)\rangle_i.$$

Baseline intervals are `[stim_start − 0.5 s, stim_start)`, entirely within the trial foreperiod. Invalid event order, duplicated stimuli, overlapping intervals, and intervals outside the observed spike span are excluded. No clock offsets are invented. At least 30 valid trials are required. A neuron needs at least 50 baseline spikes, a rate of at least 1 Hz, and nonzero across-trial variance in every bin. These filters apply before fitting.

Average eligible neuronal ACFs equally within each recording and area. Then average complete recordings equally across areas. Individual recording fits are diagnostics and do not select the primary cohort. Spikes, neurons, bin pairs, and lags are not independent animal replicates.'''),
        code(DATA_FUNCTIONS, id='q10-classical-data-functions'),
        code(EXTRACT, id='q10-classical-extract'),
        md(r'''## Exponential fit and quality control

Fit the pooled area ACF with positive amplitude and a free offset:

$$\bar R_a(t)=A_a e^{-t/\tau_a}+C_a.$$

Here, **tau is the e-folding decay time in ms**. Fit positive lags only, using a log-grid search followed by bounded refinement. Accept fits with at least five lag points, R² ≥ 0.5, positive amplitude, plausible correlation parameters, and tau away from its 5–2000 ms bounds. A bound is a numerical constraint, not a measured timescale. Early-lag adaptation can affect a 25 ms fit, so later fit starts are shown below.'''),
        code(FIT_FUNCTIONS, id='q10-classical-fit-functions'),
        md('''## Paired statistics and Holm correction

Resample complete recordings jointly across all three areas and refit every pooled decay (5,000 primary bootstrap draws). Area and contrast intervals are pointwise 95% percentile intervals. Suppress intervals and tests when the observed fit fails QC or fewer than 80% of relevant bootstrap draws pass QC. Report the success fraction; conditional intervals can be unreliable when fits fail often.

For testable contrasts, swap the **entire area ACF curves within each recording**, pool, and refit both curves. The statistic is tau(area B) − tau(area A). Enumerate all swaps for up to 12 recordings; otherwise use 9,999 random swaps with a fixed seed and a +1 Monte Carlo correction. This two-sided test assumes area-label exchangeability of full curves under the null, which is stronger than equality of tau alone. Finite constrained fits enter the null even if they hit a bound; undefined fits invalidate the test rather than being discarded.

Apply **Holm correction across all three contrasts**. An unestimable contrast keeps its place in that family with p=1 internally and is displayed as unavailable. A uniquely shortest area requires reliable fits in all areas and significant Holm-adjusted comparisons against both alternatives. The bootstrap intervals themselves are not multiplicity-adjusted.'''),
        code(STATISTICS, id='q10-classical-statistics-functions'),
        code(ANALYZE, id='q10-classical-analyze'),
        md('## Primary lag curves, fitted decays, and paired comparisons'),
        code(PLOTS, id='q10-classical-plots'),
        md('''## Sensitivity and computed answer

The same classical estimator is repeated with fit starts at 50 and 100 ms, 50 ms bins, and a 1 s baseline with 25 ms lags through 800 ms. Sensitivity analyses use 2,000 bootstrap draws and form separate exploratory Holm families. Eligibility and retained recordings can change with bin width or baseline duration. A changing ordering indicates sensitivity to analysis choices.

A population ACF can combine several decay processes. More lag points cannot establish a well-defined exponential timescale in an area whose ACF is flat, nonmonotonic, or poorly identified. The result concerns the pre-stimulus task state and these anonymous area IDs.'''),
        code(SENSITIVITY_REPORT, id='q10-classical-report'),
    ]
    for cell in nb.cells:
        if cell.cell_type == 'code':
            compile(cell.source, cell.id, 'exec')
    path = Path(__file__).resolve().parent / 'final' / 'Q10.ipynb'
    nbf.write(nb, path)
    if execute:
        from nbclient import NotebookClient
        client = NotebookClient(nb, timeout=1800, kernel_name='python3',
            resources={'metadata': {'path': str(path.parent)}})
        client.on_cell_start = lambda cell, cell_index, **kw: print(f'Running cell {cell_index}', flush=True)
        try:
            client.execute()
        finally:
            nbf.write(nb, path)
    print(f'Created {path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    build(execute=parser.parse_args().execute)
