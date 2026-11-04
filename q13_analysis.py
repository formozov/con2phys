"""Q13: trial-weighted, neuron-count-matched participation ratios.

Inputs are read only. See q13_results/report.md for the estimand and limits.
"""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = ROOT / 'q13_results'
EVENTS = ['trial_start', 'stim_start', 'outcome', 'trial_end']
AREAS = [1, 2, 3]
SEED = 13
REPEATS = 100
PRIMARY_N = 5
COLORS = ['#246bce', '#db8131', '#8b60be']


def discover(data):
    folders = sorted({p.parent for pat in ('*/spikes.npy', '*/*/spikes.npy')
                      for p in Path(data).glob(pat) if p.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    if not folders or len({p.name for p in folders}) != len(folders):
        raise ValueError('Need unique numeric mouse folders.')
    return folders


def timing_qc(trials, spike_min, spike_max):
    """No behavioral-label filtering. Keep separate validity/cap/length flags."""
    v = trials[EVENTS].to_numpy(float)
    reason = np.full(len(v), 'ok', dtype=object)
    def reject(mask, label):
        reason[(reason == 'ok') & mask] = label
    reject(~np.isfinite(v).all(axis=1), 'nonfinite_event')
    reject(~(np.diff(v, axis=1) > 0).all(axis=1), 'invalid_event_order')
    reject(trials.trial_start.duplicated().to_numpy(), 'duplicate_trial_start')
    reject(trials.stim_start.duplicated().to_numpy(), 'duplicate_stimulus')
    reject((v[:, 0] < spike_min) | (v[:, 3] > spike_max), 'outside_observed_spike_span')
    starts = np.unique(v[np.isfinite(v[:, 0]), 0])
    ix = np.searchsorted(starts, v[:, 0], side='right')
    following = np.full(len(v), np.inf)
    use = ix < len(starts)
    following[use] = starts[ix[use]]
    reject(v[:, 3] > following + 1e-9, 'overlaps_next_trial')
    out = trials[EVENTS + [c for c in ['variable_A', 'variable_B', 'variable_C'] if c in trials]].copy()
    out.insert(0, 'trial_row', np.arange(len(v)))
    out['status'] = reason
    out['foreperiod_s'], out['stimulus_to_outcome_s'], out['post_outcome_s'] = np.diff(v, axis=1).T
    out['within_30s_cap'] = (np.diff(v, axis=1) <= 30).all(axis=1)
    out['at_least_100ms'] = out.stimulus_to_outcome_s >= .1
    out['primary_keep'] = out.status.eq('ok') & out.within_30s_cap & out.at_least_100ms
    out['uncapped_keep'] = out.status.eq('ok') & out.at_least_100ms
    return out


def load_recording(folder):
    s = np.load(folder / 'spikes.npy').ravel()
    c = np.load(folder / 'clusters.npy').ravel()
    meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
    ids, areas = np.asarray(meta['cluster_id']).ravel(), np.asarray(meta['brain_area']).ravel()
    if (not len(s) or len(s) != len(c) or not np.isfinite(s).all()
            or len(ids) != len(areas) or len(np.unique(ids)) != len(ids)
            or not np.isin(c, ids).all() or not np.isin(areas, AREAS).all()):
        raise ValueError(f'Invalid metadata: {folder}')
    order = np.argsort(c, kind='stable')
    c, s = c[order], s[order]
    trains = [np.sort(s[np.searchsorted(c, unit, side='left'):np.searchsorted(c, unit, side='right')])
              for unit in ids]
    trials = pd.read_csv(folder / 'trial_data.csv')
    return ids, areas, trains, timing_qc(trials, s.min(), s.max())


def bin_activity(trains, intervals, width, fraction=(0., 1.)):
    """Complete physical-time bins only, with exact half-open spike inclusion.

    Returns counts, source-interval index per bin and dropped tail per interval.
    Never concatenates spike trains across trials before binning.
    """
    intervals = np.asarray(intervals, float)
    lo = intervals[:, 0] + np.diff(intervals, axis=1).ravel() * fraction[0]
    hi = intervals[:, 0] + np.diff(intervals, axis=1).ravel() * fraction[1]
    n = np.floor((hi-lo) / width + 1e-9).astype(int)
    # Build each edge once, so adjacent bins share exactly the same float.
    # Computing right=left+width can otherwise double-count a boundary spike.
    edges = [np.minimum(a + np.arange(k+1)*width, b) for a,b,k in zip(lo,hi,n)]
    left = np.concatenate([e[:-1] for e in edges])
    right = np.concatenate([e[1:] for e in edges])
    counts = np.column_stack([np.searchsorted(s, right, side='left') -
                              np.searchsorted(s, left, side='left') for s in trains])
    return counts.astype(float), np.repeat(np.arange(len(n)), n), hi-lo-n*width


def covariance(x, trial_index=None):
    """Population covariance; equal trial mass when trial_index is provided.

    The scalar covariance denominator cancels from the participation ratio.
    """
    x = np.asarray(x, float)
    if len(x) < 2:
        raise ValueError('Need at least two observations.')
    if trial_index is None:
        weights = np.full(len(x), 1/len(x))
    else:
        _, inverse, count = np.unique(trial_index, return_inverse=True, return_counts=True)
        weights = 1 / count[inverse] / len(count)
    z = x - weights @ x
    return (z.T * weights) @ z


def participation_ratio(cov):
    """PR=(tr C)^2/tr(C^2). All-silent populations return NaN, not zero."""
    cov = np.asarray(cov, float)
    denominator = np.sum(cov*cov)
    return float(np.trace(cov)**2 / denominator) if denominator > 0 else np.nan


def holm(p):
    result = np.empty(len(p))
    running = 0.
    for rank, k in enumerate(np.argsort(p)):
        running = max(running, min(1., p[k]*(len(p)-rank)))
        result[k] = running
    return result


def signflip(d):
    d = np.asarray(d, float)
    if len(d) > 22:
        raise ValueError('Exact enumeration limited to 22 mice.')
    total = 0
    for start in range(0, 2**len(d), 4096):
        bits = np.arange(start, min(start+4096, 2**len(d)), dtype=np.uint64)
        signs = 2*((bits[:, None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)-1
        total += (np.abs(signs @ d / len(d)) >= abs(d.mean())-1e-12).sum()
    return float(total / 2**len(d))


def summarize(scores):
    keys = ['variant', 'segment', 'bin_ms', 'n_setting']
    per_mouse = scores.groupby(keys+['mouse', 'area'], as_index=False).agg(
        pr=('pr', 'mean'), pr_sd_subsets=('pr', 'std'), n_neurons=('n_neurons', 'first'),
        n_bins=('n_bins', 'first'), n_trials=('n_trials', 'first'),
        undefined_subsets=('pr', lambda s: int(s.isna().sum())))
    rows, contrasts = [], []
    for key, g in per_mouse.groupby(keys):
        common = dict(zip(keys, key))
        wide = g.pivot(index='mouse', columns='area', values='pr').reindex(columns=AREAS).dropna()
        if len(wide) < 2:
            continue
        v = wide.to_numpy()
        rng = np.random.default_rng(SEED)
        boot = v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
        for i, area in enumerate(AREAS):
            rows.append(dict(**common, area=area, n_mice=len(v), mean=v[:, i].mean(),
                ci_low=np.quantile(boot[:, i], .025), ci_high=np.quantile(boot[:, i], .975)))
        tests = []
        for i, j in combinations(range(3), 2):
            d, b = v[:, i]-v[:, j], boot[:, i]-boot[:, j]
            tests.append(dict(**common, area_a=AREAS[i], area_b=AREAS[j], n_mice=len(v),
                difference=d.mean(), ci_low=np.quantile(b, .025), ci_high=np.quantile(b, .975),
                p=signflip(d), n_a_higher=int((d>0).sum())))
        for row, p in zip(tests, holm([t['p'] for t in tests])):
            row['p_holm'] = p
        contrasts.extend(tests)
    return per_mouse, pd.DataFrame(rows), pd.DataFrame(contrasts)


def is_primary(frame):
    return frame.query("variant == 'counts_trial_weighted' and segment == 'full' and bin_ms == 20 and n_setting == '5'")


def make_plots(per_mouse, summary, qc, spectra, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    p = is_primary(per_mouse).pivot(index='mouse', columns='area', values='pr')
    for _, row in p.iterrows():
        axes[0].plot(AREAS, row, 'o-', color='#abb5c3', alpha=.55, lw=.8, ms=3)
    g = is_primary(summary).set_index('area').loc[AREAS]
    axes[0].errorbar(AREAS, g['mean'], yerr=[g['mean']-g.ci_low, g.ci_high-g['mean']],
                     fmt='o', color='#142f54', capsize=6, lw=3)
    axes[0].set(title='Matched 5 neurons, 20 ms', ylabel='Participation ratio (effective dimensions)', xticks=AREAS)
    for area, color in zip(AREAS, COLORS):
        g = summary.query("variant == 'counts_trial_weighted' and segment == 'full' and n_setting == '5' and area == @area")
        axes[1].plot(g.bin_ms, g['mean'], 'o-', color=color, label=f'Area {area}')
        g = summary.query("variant == 'counts_trial_weighted' and segment == 'full' and bin_ms == 20 and area == @area and n_setting != 'within_mouse_min' and n_setting != 'all'").copy()
        g['n'] = g.n_setting.astype(int)
        g = g.sort_values('n')
        axes[2].plot(g.n, g['mean'], 'o-', color=color, label=f'Area {area}')
    axes[1].set(title='Bin-width sensitivity', xlabel='Bin width (ms)', ylabel='Participation ratio')
    axes[2].set(title='Neuron-count sensitivity', xlabel='Neurons per area (cohort varies)', ylabel='Participation ratio')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].legend()
    fig.savefig(out/'dimensionality.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for label, col in [('Start to stimulus', 'foreperiod_s'), ('Stimulus to outcome', 'stimulus_to_outcome_s'), ('Outcome to end', 'post_outcome_s')]:
        a = np.sort(qc.loc[qc.primary_keep, col])
        axes[0].plot(a, np.arange(1, len(a)+1)/len(a), label=label)
    axes[0].set(xscale='log', xlabel='Interval duration (s, log scale)', ylabel='Cumulative fraction of retained trials')
    axes[0].legend(fontsize=8)
    for area, color in zip(AREAS, COLORS):
        g = spectra.query('area == @area').groupby('pc', as_index=False).fraction.mean()
        axes[1].plot(g.pc, g.fraction, 'o-', color=color, label=f'Area {area}')
    axes[1].set(xlabel='Principal component', ylabel='Mean fraction of variance', title='Matched-population eigenspectra')
    axes[1].legend()
    fig.savefig(out/'intervals_and_spectra.png', dpi=170)
    plt.close(fig)


def write_report(summary, paired, recordings, qc, out):
    p, tests = is_primary(summary), is_primary(paired)
    winner = int(p.loc[p['mean'].idxmax(), 'area'])
    comparisons = tests[(tests.area_a == winner) | (tests.area_b == winner)]
    unique = all(r.p_holm < .05 and (r.difference if r.area_a == winner else -r.difference)>0
                 for r in comparisons.itertuples())
    answer = f'Area {winner} has the highest mean participation ratio'
    answer += ' and exceeds both other areas in the primary paired tests.' if unique else '; a unique highest area is not established by the primary paired tests.'
    lines = ['# Q13: In which brain area is neural activity most dimensional?', '', '**'+answer+'**', '',
        'Primary estimate: total spike-count covariance during **[stim_start, outcome)**, 20-ms bins, exactly **5 neurons per area**, equal weight per retained trial, and equal weight per mouse. Units are effective linear dimensions (dimensionless).', '',
        '| Brain area | Mean PR | Mouse-bootstrap 95% CI | Mice |', '|---|---:|---:|---:|']
    for r in p.itertuples():
        lines.append(f'| Area {r.area} | {r.mean:.3f} | {r.ci_low:.3f} to {r.ci_high:.3f} | {r.n_mice} |')
    lines += ['', '| Paired contrast | Mean PR difference | 95% CI | Exact p | Holm p |', '|---|---:|---:|---:|---:|']
    for r in tests.itertuples():
        lines.append(f'| Area {r.area_a} minus {r.area_b} | {r.difference:.3f} | {r.ci_low:.3f} to {r.ci_high:.3f} | {r.p:.6g} | {r.p_holm:.6g} |')
    lines += ['', '![Dimensionality comparisons](dimensionality.png)', '', '## Task intervals and segment meaning', '',
        'The supplied data_structure.pdf identifies 18 mice, three simultaneously recorded anonymous brain areas, single-unit spikes and LFPs. The timestamps are in seconds and aligned to electrophysiology. Anatomical identities, stimulus offsets, movement events and detailed task rules are deliberately not supplied. Area numbers must not be assigned anatomical names.', '',
        '- `[trial_start, stim_start)`: pre-stimulus foreperiod; described for timing context, excluded from Q13 covariance.',
        '- `[stim_start, outcome)`: the complete analysis interval, from stimulus presentation until reward or punishment time. It can include sensory processing, behavior and waiting, but those components cannot be separated from the supplied events. Stimulus onset does not imply the stimulus remains on throughout this interval.',
        '- `[outcome, trial_end)`: post-outcome period; excluded, including the outcome timestamp itself.',
        '- Early, middle and late thirds split each retained stimulus-to-outcome interval by relative time. These are descriptive partitions, not identified behavioral stages. Each third is binned separately at 20 ms.', '',
        'Primary interval-duration summaries (pooled trials, descriptive only):', '',
        '| Interval | Median (s) | IQR (s) | Range (s) |', '|---|---:|---:|---:|']
    for label, col in [('Foreperiod', 'foreperiod_s'), ('Stimulus to outcome', 'stimulus_to_outcome_s'), ('Post outcome', 'post_outcome_s')]:
        s = qc.loc[qc.primary_keep, col]
        lines.append(f'| {label} | {s.median():.3f} | {s.quantile(.25):.3f} to {s.quantile(.75):.3f} | {s.min():.3f} to {s.max():.3f} |')
    lines += ['', '![Timing and spectra](intervals_and_spectra.png)', '', '## Inclusion and binning', '',
        f'Analyzed {len(recordings)} mice with {int(qc.primary_keep.sum()):,} primary trials out of {len(qc):,} rows. Timing-valid uncapped trials of at least 100 ms: {int(qc.uncapped_keep.sum()):,}. No A/B/C label or firing-rate threshold is used for selection.', '',
        'Timing validity requires finite strictly increasing events, unique trial starts and stimulus times, no overlap with the next distinct trial start, and the whole trial within the observed spike span. The observed spike span is a conservative recording-coverage proxy, not a hardware acquisition boundary. The primary analysis follows the earlier questions by requiring every task phase to be at most 30 s. An uncapped sensitivity includes long but otherwise timing-valid trials. A common minimum stimulus-to-outcome duration of 100 ms permits all tested bin widths on the same trials. These criteria are fixed before area comparison.', '',
        'First-failure timing QC: '+', '.join(f'{k}: {v:,}' for k,v in qc.status.value_counts().items())+'.',
        f'Among timing-valid rows, {int((qc.status.eq("ok") & ~qc.within_30s_cap).sum())} fail the 30-s cap; among timing-valid capped rows, {int((qc.status.eq("ok") & qc.within_30s_cap & ~qc.at_least_100ms).sum())} fail the 100-ms minimum. C-label retention is tabulated in trial_category_counts.csv.', '',
        'Each trial supplies contiguous complete bins of exactly 10, 20, 50 or 100 ms from stimulus onset. Incomplete tails shorter than one bin are discarded, never padded or stretched. Both bin edges use left search insertion: a spike at the left edge is included; a spike at the right edge is excluded. Bins never cross the outcome, an inter-trial interval or a third boundary. All areas use exactly the same observations within each setting. No smoothing or baseline subtraction is applied. Counts and rates give identical PR for fixed-width bins because the common scale cancels.', '',
        '## Covariance and participation ratio', '',
        r'For bin-by-neuron activity X, center each neuron by its weighted mean. For trial t with B_t complete bins, use weight w_tb = 1/(T B_t). Then C = sum_tb w_tb (x_tb - mu)(x_tb - mu)^T. Each trial has total weight 1/T regardless of its duration. The population covariance divisor is used; any common scalar divisor cancels from PR.', '',
        r'**PR = (sum_i lambda_i)^2 / sum_i lambda_i^2 = (tr C)^2 / tr(C^2)**, where lambda_i are covariance eigenvalues. PR is 1 for rank-one activity and N for equal variance in N orthogonal directions. An entirely constant population has undefined PR and is recorded as NaN. Constant neurons contribute zero variance and remain in the nominated population; the correlation control uses zero rows/columns for them.', '',
        'This is total observed linear dimensionality, combining task-locked changes, trial variability and spike-count noise. It is not a nonlinear intrinsic dimension, a noise-corrected latent dimension, or a measure of information about a particular task variable. Independent spike noise can increase PR. The covariance is centered across the selected segment; no trial average is subtracted.', '',
        '## Neuron and observation controls', '',
        f'Primary: draw {REPEATS} subsets without replacement within each mouse-area, with exactly 5 neurons per subset, using seed {SEED}. Average PR across subsets before inference. Five is the largest fixed count available in every mouse-area. Subset repeats are Monte Carlo integration over recorded units, not independent biological replicates. The same subset sequence is reused across bin widths, scalings and segment settings. subset_units.csv records every sampled cluster ID.', '',
        'Count sensitivity uses 3, 5, 10 and 20 neurons, restricting each setting to mice with enough units in all three areas. Larger-count curves change the cohort and cannot establish a pure neuron-count effect; cohort membership is exported. A further setting matches the minimum area count separately within each mouse. The all-neuron setting is descriptive and confounded by different recorded unit counts; PR/N alone does not remove that confound.', '',
        'Additional controls at 20 ms and N=5: square-root counts reduce large-rate variance dominance; correlation covariance standardizes each nonconstant neuron; time-weighted covariance gives each bin equal weight; a 500-bin time-weighted control uses exactly 500 shared observations per mouse; and uncapped trial-weighted covariance checks the 30-s cap. These define different estimands. Correlation PR especially can be inflated by sparse independent noise and is not a replacement for the primary result. The 500-bin control is one fixed random bin sample per mouse, not a trial-resampling uncertainty estimate.', '',
        '## Sensitivity results', '',
        '| Variant | Segment | Bin (ms) | Neurons | Mice | Largest mean | Area 1 / 2 / 3 PR |', '|---|---|---:|---|---:|---|---|']
    for key, g in summary.groupby(['variant', 'segment', 'bin_ms', 'n_setting'], sort=False):
        variant, segment, width, n = key
        g = g.set_index('area').loc[AREAS]
        lines.append(f'| {variant} | {segment} | {width} | {n} | {int(g.n_mice.iloc[0])} | Area {int(g["mean"].idxmax())} | '+ ' / '.join(f'{x:.3f}' for x in g['mean'])+' |')
    lines += ['', '## Statistical interpretation and limits', '',
        'Mice are the independent units. Paired exact two-sided sign-flip tests enumerate all mouse sign assignments; the test assumes independent mice and sign exchangeability of within-mouse differences under the null. Holm correction covers the three primary area contrasts. Percentile 95% intervals use 10,000 paired mouse resamples, conditional on the observed trials and subset integration. Trials, bins and sampled subsets do not increase the biological sample size. Secondary comparisons receive Holm correction within each three-area family but are exploratory, without correction across all sensitivity settings.', '',
        'A descriptive maximum is distinguished from a unique supported winner. Any winner applies to the stated population, representation and timescale. Different scale controls may change the answer; the sensitivity table must be read alongside the primary estimate. Finite sampling and temporal autocorrelation can bias covariance eigenvalues. Matching neurons and a fixed-bin-count control reduce sampling differences but do not recover the dimensionality of an entire brain area or eliminate noise and firing-rate confounds. No extrapolation to unrecorded neurons is made.', '',
        '## Reproduction and provenance', '',
        'Run `python q13_analysis.py`, then `python build_q13_notebook.py`. Set `--data` and `--out` to override locations. Q13.ipynb includes executed results and can rerun the analysis with RECOMPUTE=True. The standalone interactive webpage is q13_site/dist/index.html and works offline. Outputs include per-repeat/per-mouse scores, paired comparisons, eigenvalue fractions, trial/bin/unit QC, sampled cluster IDs, software versions and SHA-256 hashes. Raw inputs and previous question results are unchanged.', '',
        'Method references: [Gao et al., A theory of multineuronal dimensionality, dynamics and measurement](https://ganguli-gang.stanford.edu/pdf/17.theory.measurement.pdf); [Mazzucato et al., Stimuli Reduce the Dimensionality of Cortical Activity](https://pmc.ncbi.nlm.nih.gov/articles/PMC4756130/). These support the PR definition and its ensemble-size dependence; the analysis choices above are specific to this dataset.', '']
    (out/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return answer


def main(data=DATA, out=OUT):
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores, subsets, qc_all, recs, bins_qc, units_qc, spectra, manifest = [], [], [], [], [], [], [], []
    population_records = [[], [], [], [], []]
    covariance_cache = {}
    from q13_population import analyze_population, finish_population
    with threadpool_limits(limits=1):
        for folder in discover(data):
            mouse = int(folder.name)
            ids, areas, trains, qc = load_recording(folder)
            qc.insert(0, 'mouse', mouse)
            qc_all.append(qc)
            primary = qc.loc[qc.primary_keep]
            uncapped = qc.loc[qc.uncapped_keep]
            if len(primary) < 20:
                raise ValueError(f'Mouse {mouse}: too few trials')
            counts_area = {a: int((areas == a).sum()) for a in AREAS}
            if min(counts_area.values()) < PRIMARY_N:
                raise ValueError('Primary N=5 unsupported; revise fixed count explicitly.')
            recs.append(dict(mouse=mouse, n_source=len(qc), n_primary=len(primary), n_uncapped=len(uncapped),
                             **{f'units_area_{a}': n for a,n in counts_area.items()}))
            # Cache subsets once per mouse, then reuse them across every setting.
            chosen = {}
            for setting in ['3', '5', '10', '20', 'within_mouse_min', 'all']:
                for a in AREAS:
                    available = np.flatnonzero(areas == a)
                    n = min(counts_area.values()) if setting == 'within_mouse_min' else (len(available) if setting == 'all' else int(setting))
                    if setting not in ['all', 'within_mouse_min'] and int(setting) > min(counts_area.values()):
                        continue
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, mouse, a, n]))
                    draws = [available] if setting == 'all' else [rng.choice(available, n, replace=False) for _ in range(REPEATS)]
                    chosen[setting, a] = draws
                    for repeat, ix in enumerate(draws):
                        subsets.append(dict(mouse=mouse, area=a, n_setting=setting, repeat=repeat,
                            n_neurons=n, cluster_ids=';'.join(str(int(x)) for x in ids[ix])))
            configs = [('full', width, (0., 1.)) for width in [.01, .02, .05, .1]]
            configs += [(name, .02, (i/3, (i+1)/3)) for i,name in enumerate(['early', 'middle', 'late'])]
            for segment, width, fraction in configs:
                x, ti, tails = bin_activity(trains, primary[['stim_start', 'outcome']].to_numpy(), width, fraction)
                bins_qc.append(dict(mouse=mouse, segment=segment, bin_ms=int(width*1000),
                    n_trials=len(primary), n_bins=len(x), min_bins_per_trial=np.bincount(ti).min(),
                    dropped_tail_s=tails.sum(), mean_tail_ms=tails.mean()*1000,
                    median_bins_per_trial=float(np.median(np.bincount(ti)))))
                covs = {'counts_trial_weighted': covariance(x, ti)}
                if segment == 'full':
                    for a in AREAS:
                        ix_area = np.flatnonzero(areas == a)
                        c_area = covs['counts_trial_weighted'][np.ix_(ix_area,ix_area)]
                        key = f'mouse_{mouse}_area_{a}_bin_{int(width*1000)}'
                        covariance_cache[key] = c_area
                        covariance_cache[key+'_ids'] = ids[ix_area]
                        additions = analyze_population(c_area, ids[ix_area], mouse, a, int(width*1000),SEED,REPEATS)
                        for bucket,values in zip(population_records,additions):
                            bucket.extend(values if isinstance(values,list) else [values])
                if segment == 'full' and width == .02:
                    base = covs['counts_trial_weighted']
                    scale = np.sqrt(np.diag(base))
                    denominator = scale[:, None]*scale[None, :]
                    corr = np.divide(base, denominator, out=np.zeros_like(base), where=denominator>0)
                    covs.update(sqrt_trial_weighted=covariance(np.sqrt(x), ti),
                        correlation_trial_weighted=corr, counts_time_weighted=covariance(x))
                    if len(x) < 500:
                        raise ValueError('Need >=500 bins for sample-count control.')
                    ix = np.random.default_rng(SEED+mouse).choice(len(x), 500, replace=False)
                    covs['counts_500bins_time_weighted'] = covariance(x[ix])
                    xu, tu, _ = bin_activity(trains, uncapped[['stim_start', 'outcome']].to_numpy(), width)
                    covs['counts_uncapped_trial_weighted'] = covariance(xu, tu)
                    for k, unit in enumerate(ids):
                        units_qc.append(dict(mouse=mouse, area=int(areas[k]), cluster_id=int(unit),
                            mean_count=float(x[:, k].mean()), variance=float(base[k,k]),
                            zero_variance=bool(base[k,k] == 0)))
                for variant, cov in covs.items():
                    settings = (['3','5','10','20','within_mouse_min','all'] if width == .02 else ['5','within_mouse_min']) if variant == 'counts_trial_weighted' and segment == 'full' else ['5']
                    for setting in settings:
                        for a in AREAS:
                            if (setting,a) not in chosen:
                                continue
                            for repeat, ix in enumerate(chosen[setting,a]):
                                c = cov[np.ix_(ix, ix)]
                                n_bins = 500 if variant == 'counts_500bins_time_weighted' else (len(xu) if variant == 'counts_uncapped_trial_weighted' else len(x))
                                n_trials = len(uncapped) if variant == 'counts_uncapped_trial_weighted' else (len(np.unique(ti[np.random.default_rng(SEED+mouse).choice(len(x),500,replace=False)])) if variant == 'counts_500bins_time_weighted' else len(primary))
                                scores.append(dict(mouse=mouse, area=a, variant=variant, segment=segment,
                                    bin_ms=int(width*1000), n_setting=setting, n_neurons=len(ix), repeat=repeat,
                                    n_bins=n_bins, n_trials=n_trials, pr=participation_ratio(c)))
                                if variant == 'counts_trial_weighted' and segment == 'full' and width == .02 and setting == '5':
                                    eig = np.maximum(np.linalg.eigvalsh(c)[::-1], 0)
                                    for pc, value in enumerate(eig, 1):
                                        spectra.append(dict(mouse=mouse, area=a, repeat=repeat, pc=pc,
                                            fraction=float(value/eig.sum()) if eig.sum()>0 else np.nan))
            for name in ['spikes.npy','clusters.npy','brain_area.npy','trial_data.csv']:
                path = folder/name
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                manifest.append(dict(mouse=mouse, file=str(path), bytes=path.stat().st_size, sha256=digest))
            print(f'Mouse {mouse}: {len(primary)} trials; units {counts_area}', flush=True)
        scores, qc, recs, spectra = pd.DataFrame(scores), pd.concat(qc_all, ignore_index=True), pd.DataFrame(recs), pd.DataFrame(spectra)
        per_mouse, summary, paired = summarize(scores)
    frames = dict(repeat_scores=scores, per_mouse=per_mouse, area_summary=summary, paired_comparisons=paired,
        trial_qc=qc, recording_qc=recs, bin_qc=pd.DataFrame(bins_qc), unit_qc=pd.DataFrame(units_qc),
        subset_units=pd.DataFrame(subsets), eigenspectra=spectra, input_manifest=pd.DataFrame(manifest))
    frames['trial_category_counts'] = qc.groupby(['mouse','variable_C','status','within_30s_cap','at_least_100ms','primary_keep'], dropna=False).size().reset_index(name='n_trials')
    for name, frame in frames.items():
        frame.to_csv(out/(name+'.csv'), index=False)
    make_plots(per_mouse, summary, qc, spectra, out)
    answer = write_report(summary, paired, recs, qc, out)
    np.savez_compressed(out/'population_covariances.npz', **covariance_cache)
    frames.update(finish_population(population_records,out,summary,per_mouse,SEED))
    config = dict(seed=SEED, subset_repeats=REPEATS, bootstrap_samples=10000, data=str(data),
        primary=dict(neurons=5, bin_ms=20, segment='[stim_start,outcome)', weighting='equal trial'),
        bin_widths_ms=[10,20,50,100], neuron_grid=[3,5,10,20], max_phase_s=30, min_interval_s=.1,
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), elapsed_s=time.perf_counter()-start,
        population_extension=dict(curve_grid='every integer N from 3 to recorded area count',
            reference_sizes=[5,10,20,30],validation_splits=100,model='finite-population covariance moments',
            model_source_sha256=hashlib.sha256((ROOT/'q13_population.py').read_bytes()).hexdigest()),answer=answer)
    (out/'configuration.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(answer, flush=True)
    return frames


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    main(args.data, args.out)
