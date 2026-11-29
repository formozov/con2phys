"""Exploratory paired mouse bootstrap for the three requested Q6 spikes->LFP edges.

Uses saved per-mouse epoch medians; does not refit or qualify the underlying VARs.
"""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from q6_analysis import Q6_OPTIONS, holm


ROOT = Path(__file__).resolve().parent
PREFIX = 'bootstrap_spikes_lfp'


def paired_bootstrap_t(differences, n_resamples=100_000, seed=6, batch=2_000):
    """Two-sided null-centered bootstrap-t; rows are mice, columns are contrasts.

    All contrasts share sampled mouse indices. The plus-one Monte Carlo convention
    prevents zero reported p values; these bootstrap p values are approximate.
    """
    d = np.asarray(differences, dtype=float)
    if d.ndim != 2 or len(d) < 3 or d.shape[1] == 0 or not np.isfinite(d).all():
        raise ValueError('Need finite paired differences with at least three mice in rows.')
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:
        raise ValueError('n_resamples must be an integer of at least two.')
    if not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError('batch must be a positive integer.')
    n = len(d)
    means = d.mean(axis=0)
    errors = d.std(axis=0, ddof=1) / np.sqrt(n)
    if (errors <= 0).any():
        raise ValueError('Bootstrap-t requires variation in every mouse-level contrast.')
    observed_t = means / errors
    centered = d - means
    rng = np.random.default_rng(seed)
    exceedances = np.zeros(d.shape[1], dtype=np.int64)
    for start in range(0, n_resamples, batch):
        indices = rng.integers(n, size=(min(batch, n_resamples - start), n))
        sampled = centered[indices]
        null_means = sampled.mean(axis=1)
        null_errors = sampled.std(axis=1, ddof=1) / np.sqrt(n)
        abs_null_t = np.divide(np.abs(null_means), null_errors,
                              out=np.full_like(null_means, np.inf), where=null_errors > 0)
        abs_null_t[(null_errors == 0) & (null_means == 0)] = 0
        exceedances += (abs_null_t >= np.abs(observed_t)).sum(axis=0)
    return observed_t, (exceedances + 1) / (n_resamples + 1), exceedances


def analyze(per_mouse, n_resamples=100_000, seed=6, alpha=.05):
    """Return summaries, three Holm-corrected contrasts and complete mouse rows.

    This explicitly tests all-fit scores, including diagnostic-warning epochs.
    It leaves the qualified-only analyses and their inference gate untouched.
    """
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must be between zero and one.')
    frame = per_mouse.loc[
        per_mouse.cohort.eq('primary')
        & per_mouse.variant.eq('all_fits_descriptive')
        & per_mouse.scope.eq('spikes->LFP')
        & per_mouse.direction.isin(Q6_OPTIONS)
    ].copy()
    if frame.duplicated(['num_rec', 'direction']).any():
        raise ValueError('Need one saved median per mouse and direction.')
    wide = frame.pivot(index='num_rec', columns='direction', values='value').reindex(columns=Q6_OPTIONS)
    if np.isinf(wide.to_numpy()).any():
        raise ValueError('Infinite mouse estimates are invalid.')
    wide = wide.dropna().sort_index()
    if len(wide) < 3:
        raise ValueError('Need at least three complete mice for all three directions.')
    values = wide.to_numpy(dtype=float)
    pairs = list(combinations(range(len(Q6_OPTIONS)), 2))
    differences = np.column_stack([values[:, i] - values[:, j] for i, j in pairs])
    observed_t, pvalues, exceedances = paired_bootstrap_t(differences, n_resamples, seed)
    adjusted = holm(pvalues)

    # Uncentered paired resampling estimates pointwise percentile CIs, not null p values.
    rng = np.random.default_rng(seed + 1)
    boot = np.empty((n_resamples, len(Q6_OPTIONS)))
    for start in range(0, n_resamples, 2_000):
        count = min(2_000, n_resamples - start)
        indices = rng.integers(len(wide), size=(count, len(wide)))
        boot[start:start + count] = values[indices].mean(axis=1)
    summary = pd.DataFrame(dict(direction=Q6_OPTIONS, n_mice=len(wide), mean=values.mean(axis=0),
                                ci_low=np.quantile(boot, .025, axis=0),
                                ci_high=np.quantile(boot, .975, axis=0)))
    rows = []
    for k, (i, j) in enumerate(pairs):
        delta = boot[:, i] - boot[:, j]
        rows.append(dict(direction_a=Q6_OPTIONS[i], direction_b=Q6_OPTIONS[j],
                         n_mice=len(wide), difference=differences[:, k].mean(),
                         ci_low=np.quantile(delta, .025), ci_high=np.quantile(delta, .975),
                         t_observed=observed_t[k], null_exceedances=int(exceedances[k]),
                         p_bootstrap=pvalues[k], p_holm=adjusted[k], reject_holm=adjusted[k] < alpha,
                         inference='exploratory_all_fits', correction_family_size=len(pairs)))
    return dict(summary=summary, comparisons=pd.DataFrame(rows), mice=wide)


def run(source=ROOT / 'q6_results' / 'per_mouse.csv', out=None,
        n_resamples=100_000, seed=6, alpha=.05):
    source = Path(source)
    out = source.parent if out is None else Path(out)
    result = analyze(pd.read_csv(source), n_resamples, seed, alpha)
    out.mkdir(parents=True, exist_ok=True)
    result['summary'].to_csv(out / f'{PREFIX}_summary.csv', index=False)
    result['comparisons'].to_csv(out / f'{PREFIX}_comparisons.csv', index=False)
    result['mice'].to_csv(out / f'{PREFIX}_mice.csv')
    config = dict(scope='spikes->LFP', cohort='primary', variant='all_fits_descriptive',
                  directions=Q6_OPTIONS, correction='Holm across the three requested contrasts',
                  alpha=alpha, n_resamples=n_resamples, test_seed=seed, ci_seed=seed + 1,
                  method='two-sided null-centered paired bootstrap-t',
                  ci_method='pointwise 95% paired percentile bootstrap; not multiplicity adjusted',
                  mouse_ids=result['mice'].index.tolist(), source=str(source.resolve()),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  holm_source_sha256=hashlib.sha256((ROOT / 'q6_analysis.py').read_bytes()).hexdigest(),
                  python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  qualification='Includes diagnostic-warning fits; bootstrap does not validate VAR models.')
    (out / f'{PREFIX}_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    lines = ['# Q6: exploratory spikes-to-LFP bootstrap comparisons', '',
             f'Paired mouse bootstrap for 1->2, 3->2 and 3->1; {len(result["mice"])} complete primary-cohort mice.', '',
             '**Exploratory comparison of fitted GC scores, including diagnostic-warning epochs. '
             'This does not establish valid biological directionality or repair model diagnostics.**', '',
             '| Direction | Mean mouse median GC | Pointwise 95% bootstrap CI |',
             '|---|---:|---|']
    for row in result['summary'].itertuples():
        lines.append(f'| {row.direction} | {row.mean:.7f} | {row.ci_low:.7f} to {row.ci_high:.7f} |')
    lines += ['', '| A | B | Mean difference A - B | Pointwise 95% CI | Bootstrap p | Holm p | Reject at 0.05 |',
              '|---|---|---:|---|---:|---:|---|']
    for row in result['comparisons'].itertuples():
        lines.append(f'| {row.direction_a} | {row.direction_b} | {row.difference:.7f} | '
                     f'{row.ci_low:.7f} to {row.ci_high:.7f} | {row.p_bootstrap:.6g} | '
                     f'{row.p_holm:.6g} | {row.reject_holm} |')
    # The rejection column uses the configured alpha, including non-default runs.
    lines = [line.replace('Reject at 0.05', f'Reject at {alpha:g}') for line in lines]
    lines += ['', '## Method', '',
              'Use each mouse\'s saved median GC over fitted epochs, with equal mouse weights. '
              'Retain only complete mice across all three requested directions; preserve pairing when resampling. '
              'Primary-cohort duplicate and timing exclusions are inherited from Q6.', '',
              f'For each contrast, compute d_i = GC_i(A) - GC_i(B), and t = mean(d)/(sd(d)/sqrt(n)). '
              f'Center d at zero, draw {n_resamples:,} paired mouse resamples with replacement, and recompute t. '
              'The two-sided approximate p value is (count(|t_null| >= |t_observed|) + 1)/(B + 1). '
              f'Test seed: {seed}. Holm adjustment covers exactly the three pairwise contrasts requested here, '
              'as a separate exploratory family; it does not cover other Q6 analyses.', '',
              f'Confidence intervals use a separate uncentered paired mouse bootstrap with {n_resamples:,} resamples '
              f'(seed {seed + 1}), taking the 2.5th and 97.5th percentiles. These intervals are pointwise, '
              'not simultaneous or Holm-adjusted.', '',
              'Assumptions: independent mice, representative sampling, finite nonzero contrast variance, and '
              'adequate approximation of the sampling distribution by the empirical mouse distribution. '
              'The procedure conditions on the saved mouse medians and does not propagate within-mouse '
              'epoch-estimation uncertainty. It cannot correct biased GC scores from inadequate VAR models. '
              'The original qualified-only analysis and its missing p values are unchanged.', '',
              '## Reproduce', '',
              f'`python q6_bootstrap.py --resamples {n_resamples} --seed {seed} --alpha {alpha:g}`', '',
              f'Inputs, mouse IDs, software versions and SHA-256 hashes: `{PREFIX}_config.json`.']
    report = '\n'.join(lines) + '\n'
    (out / f'{PREFIX}_report.md').write_text(report, encoding='utf-8')
    result['report'] = report
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'q6_results' / 'per_mouse.csv')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resamples', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=6)
    parser.add_argument('--alpha', type=float, default=.05)
    args = parser.parse_args()
    print(run(args.source, args.out, args.resamples, args.seed, args.alpha)['report'])
