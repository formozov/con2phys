"""Individual-channel Q9 straight-line spectral fits in the inclusive 30-50 Hz band."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import argparse
import hashlib
import json
import platform
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.signal import welch
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits


DEFAULT_DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
DEFAULT_OUT = Path('q9_30_50hz_results')
SETTINGS = dict(algorithm_version=1, fs_hz=500, frequency_low_hz=30,
                frequency_high_hz=50, window='hann', window_seconds=4,
                overlap_fraction=0.5, detrend='constant', scaling='density',
                psd_average='mean', minimum_duration_seconds=16,
                fit_method='Tukey bisquare robust regression', tukey_c=4.685,
                max_iterations=200, tolerance=1e-8,
                line_frequency_exclusion_hz=None, channel_axis=0)
COLORS = {1: '#3274A1', 2: '#E1812C', 3: '#3A923A'}


def fit_spectrum(frequency, psd, settings=None):
    """Fit log10(PSD) = intercept + beta*log10(f); beta is the SIGNED slope.

    All positive finite bins in [30, 50] enter both fits. Robust weights can
    downweight unusual bins, including line noise; no notch/peak model is used.
    R-squared and RMSE describe unweighted log-power residuals. No independent-
    bin standard errors are claimed for correlated Welch frequency bins.
    """
    cfg = SETTINGS if settings is None else settings
    f, p = np.asarray(frequency, dtype=float), np.asarray(psd, dtype=float)
    if f.ndim != 1 or p.shape != f.shape:
        raise ValueError('Frequency and PSD must be matching 1-D arrays.')
    band = (f >= cfg['frequency_low_hz']) & (f <= cfg['frequency_high_hz'])
    use = band & np.isfinite(f) & np.isfinite(p) & (p > 0)
    if use.sum() < 8 or np.unique(f[use]).size != use.sum():
        raise ValueError('Need at least eight distinct, positive finite PSD bins.')
    x, y = np.log10(f[use]), np.log10(p[use])
    design = sm.add_constant(x, has_constant='add')
    ols = np.linalg.lstsq(design, y, rcond=None)[0]
    ols_residual = y - design @ ols
    if np.max(np.abs(ols_residual)) < 1e-12:
        # Exact synthetic power laws have zero robust scale.
        params, weights, iterations, converged = ols, np.ones(len(x)), 0, True
    else:
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            robust = sm.RLM(y, design, M=sm.robust.norms.TukeyBiweight(c=cfg['tukey_c']))
            result = robust.fit(maxiter=cfg['max_iterations'], tol=cfg['tolerance'], conv='coefs')
        params, weights = result.params, result.weights
        iterations = int(result.fit_history['iteration'])
        history = result.fit_history['params']
        converged = len(history) >= 3 and bool(np.all(
            np.abs(np.asarray(history[-1]) - np.asarray(history[-2])) <= cfg['tolerance']))
    if not np.isfinite(params).all() or not np.isfinite(weights).all() or (weights > 0).sum() < 3:
        raise ValueError('Robust fit has insufficient positive weights or nonfinite coefficients.')
    fitted = design @ params
    residual = y - fitted
    total = np.sum((y-y.mean())**2)
    row = dict(beta=float(params[1]), intercept_log10=float(params[0]),
               exponent=float(-params[1]), beta_ols=float(ols[1]),
               intercept_ols_log10=float(ols[0]),
               r_squared=float(1-np.sum(residual**2)/total) if total > 0 else None,
               rmse_log10=float(np.sqrt(np.mean(residual**2))),
               r_squared_ols=float(1-np.sum(ols_residual**2)/total) if total > 0 else None,
               rmse_ols_log10=float(np.sqrt(np.mean(ols_residual**2))),
               n_fit_bins=int(use.sum()), n_invalid_band_bins=int(band.sum()-use.sum()),
               n_downweighted_bins=int((weights < 0.5).sum()),
               effective_frequency_min_hz=float(f[use].min()),
               effective_frequency_max_hz=float(f[use].max()),
               robust_iterations=iterations, converged=converged)
    points = pd.DataFrame(dict(frequency_hz=f[use], psd=p[use], log10_frequency=x,
                               log10_psd=y, fitted_log10_psd=fitted,
                               fitted_psd=10**fitted, residual_log10=residual,
                               robust_weight=weights, fitted_ols_psd=10**(design @ ols)))
    return row, points


def channel_psd(trace, settings=None):
    cfg = SETTINGS if settings is None else settings
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 1 or len(trace) < cfg['minimum_duration_seconds']*cfg['fs_hz']:
        raise ValueError('short channel')
    if not np.isfinite(trace).all():
        raise ValueError('nonfinite channel samples')
    if np.ptp(trace) == 0:
        raise ValueError('constant channel')
    nperseg = int(cfg['window_seconds']*cfg['fs_hz'])
    return welch(trace, fs=cfg['fs_hz'], window=cfg['window'], nperseg=nperseg,
                 noverlap=int(nperseg*cfg['overlap_fraction']), detrend=cfg['detrend'],
                 scaling=cfg['scaling'], average=cfg['psd_average'])


def save_channel_plot(frequency, psd, points, row, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ax = axes[0]
    use = (frequency >= 5) & (frequency <= 100)
    ax.loglog(frequency[use], psd[use], color='0.45', lw=0.8, label='Channel Welch PSD')
    ax.axvspan(30, 50, color=COLORS[row['brain_area']], alpha=0.14)
    ax.loglog(points.frequency_hz, points.fitted_psd, color='crimson', lw=1.6, label='Robust 30-50 Hz fit')
    ax.set(title='Spectrum and fitted range', xlabel='Frequency (Hz)', ylabel='PSD (input units squared/Hz)')
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.loglog(points.frequency_hz, points.psd, '.-', color=COLORS[row['brain_area']], ms=2, lw=0.7, label='PSD bins')
    ax.loglog(points.frequency_hz, points.fitted_psd, color='crimson', label='Robust line')
    ax.loglog(points.frequency_hz, points.fitted_ols_psd, '--', color='0.3', lw=1, label='OLS line')
    down = points.robust_weight < 0.5
    ax.scatter(points.loc[down, 'frequency_hz'], points.loc[down, 'psd'], facecolors='none',
               edgecolors='black', s=20, linewidths=0.6, label='Weight < 0.5')
    r2_label = f"{row['r_squared']:.3f}" if row['r_squared'] is not None else 'undefined'
    ax.set(xlim=(30, 50), xlabel='Frequency (Hz)', title=f"beta={row['beta']:.3f}; R2={r2_label}")
    ax.legend(fontsize=7)
    # Limit tick rendering cost when exporting thousands of log-log figures.
    for ax in axes:
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_xticks([5, 10, 20, 30, 50, 100], labels=['5', '10', '20', '30', '50', '100'])
    axes[1].set_xticks([30, 35, 40, 45, 50], labels=['30', '35', '40', '45', '50'])
    fig.suptitle(f"Animal {row['animal']} | region {row['brain_area']} | channel {row['channel']} (zero-based)", fontsize=10)
    fig.subplots_adjust(left=.09, right=.98, bottom=.18, top=.81, wspace=.28)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def process_recording(source, animal, area, out, settings, resume=True):
    raw = np.load(source, mmap_mode='r', allow_pickle=False)
    try:
        return _process_array(raw, source, animal, area, out, settings, resume)
    finally:
        raw._mmap.close()


def _process_array(raw, source, animal, area, out, settings, resume):
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[0] > raw.shape[1]:
        raise ValueError(f'Expected (channels, samples), got {raw.shape}: {source}')
    folder = out / f'animal_{animal}' / f'brain_area_{area}'
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(settings=settings, source=str(source.resolve()), shape=list(raw.shape),
                     source_size=source.stat().st_size, source_mtime_ns=source.stat().st_mtime_ns,
                     numpy=np.__version__, scipy=scipy.__version__, statsmodels=sm.__version__)
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    manifest = folder / 'manifest.json'
    table = folder / 'channel_fits.csv'
    if resume and manifest.exists() and table.exists():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if previous.get('fingerprint') == fingerprint:
            frame = pd.read_csv(table)
            if len(frame) == raw.shape[0] and all((out/p).exists() for p in previous['files']):
                print(f'Cached animal {animal}, area {area}: {len(frame)} channels', flush=True)
                return frame
    rows, files = [], []
    for channel, trace in enumerate(raw):
        channel_folder = folder / f'channel_{channel:03d}'
        channel_folder.mkdir(exist_ok=True)
        row = dict(animal=animal, brain_area=area, channel=channel, channel_number=channel+1,
                   n_samples=len(trace), duration_seconds=len(trace)/settings['fs_hz'],
                   source_file=str(source.resolve()), status='ok',
                   output_folder=channel_folder.relative_to(out).as_posix())
        try:
            f, p = channel_psd(trace, settings)
            fit, points = fit_spectrum(f, p, settings)
            row.update(fit)
            if not fit['converged']:
                row['status'] = 'fit_not_converged'
        except (ValueError, RuntimeWarning, np.linalg.LinAlgError) as exc:
            row['status'] = 'excluded'
            row['reason'] = str(exc)
            for name in ['spectrum.npz', 'fit_points.csv', 'fit.png']:
                stale = channel_folder/name
                if stale.exists():
                    stale.unlink()
        else:
            np.savez_compressed(channel_folder/'spectrum.npz', frequency_hz=f, psd=p)
            points.to_csv(channel_folder/'fit_points.csv', index=False)
            save_channel_plot(f, p, points, row, channel_folder/'fit.png')
            files.extend((channel_folder/name).relative_to(out).as_posix()
                         for name in ['spectrum.npz', 'fit_points.csv', 'fit.png'])
        write_json(channel_folder/'fit.json', row)
        files.append((channel_folder/'fit.json').relative_to(out).as_posix())
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(table, index=False)
    write_json(manifest, dict(fingerprint=fingerprint, **signature, files=files))
    print(f"Finished animal {animal}, area {area}: {len(frame)} channels; {int((frame.status == 'ok').sum())} valid fits", flush=True)
    return frame


def distribution_panel(ax, group, bins, title):
    for area, color in COLORS.items():
        values = group.loc[group.brain_area == area, 'beta'].dropna().to_numpy()
        if len(values):
            ax.hist(values, bins=bins, density=True, histtype='step', lw=1.3,
                    color=color, label=f'Region {area} (n={len(values)})')
    ax.set(title=title, xlabel='Signed slope beta', ylabel='Channel density')
    ax.legend(fontsize=7)


def summarize_and_plot(channels, out):
    good = channels.loc[channels.status == 'ok'].copy()
    if good.empty:
        raise ValueError('No converged channel fits; inspect channel_fits.csv for exclusions.')
    animal_area = good.groupby(['animal', 'brain_area']).agg(
        n_channels=('beta', 'size'), beta_median=('beta', 'median'), beta_mean=('beta', 'mean'),
        beta_std=('beta', 'std'), beta_q25=('beta', lambda x: x.quantile(.25)),
        beta_q75=('beta', lambda x: x.quantile(.75)), median_r_squared=('r_squared', 'median'),
        beta_ols_median=('beta_ols', 'median')).reset_index()
    animal_area.to_csv(out/'animal_region_summary.csv', index=False)
    region = animal_area.groupby('brain_area').agg(
        n_animals=('animal', 'nunique'), total_channels=('n_channels', 'sum'),
        mean_animal_median_beta=('beta_median', 'mean'),
        median_animal_median_beta=('beta_median', 'median'),
        sd_animal_median_beta=('beta_median', 'std')).reset_index()
    region.to_csv(out/'region_summary.csv', index=False)
    bins = np.linspace(good.beta.min()-0.05, good.beta.max()+0.05, 45)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    distribution_panel(axes[0], good, bins, 'All channels pooled (descriptive)')
    for area, color in COLORS.items():
        values = np.sort(good.loc[good.brain_area == area, 'beta'].to_numpy())
        if len(values):
            axes[1].step(values, np.arange(1, len(values)+1)/len(values), color=color, label=f'Region {area}')
    axes[1].set(xlabel='Signed slope beta', ylabel='Fraction of channels', title='Empirical cumulative distributions')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out/'beta_distributions_by_region.png', dpi=160)
    plt.close(fig)

    animals = sorted(channels.animal.unique())
    nrows = int(np.ceil(len(animals)/3))
    fig, axes = plt.subplots(nrows, 3, figsize=(14, 2.8*nrows), squeeze=False)
    for ax, animal in zip(axes.flat, animals):
        group = good[good.animal == animal]
        distribution_panel(ax, group, bins, f'Animal {animal}')
        animal_folder = out / f'animal_{animal}'
        channels[channels.animal == animal].to_csv(animal_folder/'channel_fits.csv', index=False)
        small, small_ax = plt.subplots(figsize=(6.5, 3.8))
        distribution_panel(small_ax, group, bins, f'Animal {animal}: channel beta distributions')
        small.tight_layout()
        small.savefig(animal_folder/'beta_distributions.png', dpi=140)
        plt.close(small)
    for ax in list(axes.flat)[len(animals):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(out/'beta_distributions_by_animal.png', dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    positions = {a: i for i, a in enumerate(animals)}
    for area, color in COLORS.items():
        groups = [good.loc[(good.animal == animal) & (good.brain_area == area), 'beta'].to_numpy() for animal in animals]
        occupied = [(i, values) for i, values in enumerate(groups) if len(values)]
        if occupied:
            boxes = axes[0].boxplot([v for _, v in occupied],
                positions=[i+(area-2)*.24 for i, _ in occupied], widths=.2,
                patch_artist=True, showfliers=False, manage_ticks=False)
            for box in boxes['boxes']:
                box.set_facecolor(color)
            axes[0].plot([], [], color=color, lw=5, label=f'Region {area}')
        subset = animal_area[animal_area.brain_area == area]
        axes[1].plot(subset.animal.map(positions), subset.beta_median, 'o-', ms=4, color=color, label=f'Region {area}')
    for ax in axes:
        ax.set(xticks=range(len(animals)), xticklabels=animals, xlabel='Animal', ylabel='Signed slope beta')
        ax.tick_params(axis='x', labelsize=8)
        ax.legend(fontsize=8)
    axes[0].set_title('Channel distributions: median and IQR (whiskers 1.5 IQR)')
    axes[1].set_title('One channel-median per animal and region')
    fig.tight_layout()
    fig.savefig(out/'beta_across_animals_and_regions.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for area, color in COLORS.items():
        group = good[good.brain_area == area]
        axes[0].scatter(group.beta, group.r_squared, s=5, alpha=.4, color=color, label=f'Region {area}')
        axes[1].scatter(group.beta_ols, group.beta, s=5, alpha=.4, color=color)
    axes[0].set(xlabel='Robust beta', ylabel='Unweighted log-power R squared', title='Fit diagnostics (no R squared threshold)')
    axes[0].legend()
    limits = [min(good.beta.min(), good.beta_ols.min()), max(good.beta.max(), good.beta_ols.max())]
    axes[1].plot(limits, limits, '--', color='black', lw=1)
    axes[1].set(xlabel='OLS beta', ylabel='Robust beta', title='Sensitivity to robust weighting')
    fig.tight_layout()
    fig.savefig(out/'fit_diagnostics.png', dpi=160)
    plt.close(fig)
    return animal_area, region


def holm_adjust(pvalues):
    """Holm step-down family-wise adjustment, preserving contrast order."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Holm adjustment requires finite p values between zero and one.')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted


def paired_mean_bootstrap(values, n_resamples=100_000, seed=9, alpha=.05, batch=2_000):
    """Resample animal rows jointly across regions, keeping regional pairing.

    Uncentered resamples give pointwise percentile confidence intervals. A
    separate null-centered, studentized paired bootstrap gives two-sided p
    values for zero mean differences. Both bootstraps resample animals only.
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 2 or v.shape[0] < 3 or v.shape[1] < 2 or not np.isfinite(v).all():
        raise ValueError('Need at least three finite complete animal rows and two regions.')
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 2:
        raise ValueError('n_resamples must be an integer of at least two.')
    if not isinstance(batch, (int, np.integer)) or batch < 1:
        raise ValueError('batch must be a positive integer.')
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('alpha must be between zero and one.')
    n = len(v)
    pairs = list(combinations(range(v.shape[1]), 2))
    differences = np.column_stack([v[:, i]-v[:, j] for i, j in pairs])
    observed_mean = differences.mean(axis=0)
    observed_se = differences.std(axis=0, ddof=1)/np.sqrt(n)
    if (observed_se <= 0).any():
        raise ValueError('Bootstrap-t requires nonzero between-animal variance in every contrast.')
    observed_t = observed_mean/observed_se
    centered = differences-observed_mean
    rng_test, rng_ci = np.random.default_rng(seed), np.random.default_rng(seed+1)
    exceedances = np.zeros(len(pairs), dtype=np.int64)
    boot = np.empty((n_resamples, v.shape[1]))
    for start in range(0, n_resamples, batch):
        count = min(batch, n_resamples-start)
        indices = rng_test.integers(n, size=(count, n))
        sampled_null = centered[indices]
        null_mean = sampled_null.mean(axis=1)
        null_se = sampled_null.std(axis=1, ddof=1)/np.sqrt(n)
        null_t = np.divide(np.abs(null_mean), null_se,
                           out=np.full_like(null_mean, np.inf), where=null_se > 0)
        null_t[(null_se == 0) & (null_mean == 0)] = 0
        exceedances += (null_t >= np.abs(observed_t)).sum(axis=0)
        ci_indices = rng_ci.integers(n, size=(count, n))
        boot[start:start+count] = v[ci_indices].mean(axis=1)
    pvalues = (exceedances+1)/(n_resamples+1)
    rows = []
    adjusted = holm_adjust(pvalues)
    for k, (i, j) in enumerate(pairs):
        delta = boot[:, i]-boot[:, j]
        rows.append(dict(index_a=i, index_b=j, mean_difference=float(observed_mean[k]),
                         ci_low=float(np.quantile(delta, alpha/2)),
                         ci_high=float(np.quantile(delta, 1-alpha/2)),
                         t_observed=float(observed_t[k]), null_exceedances=int(exceedances[k]),
                         p_bootstrap=float(pvalues[k]), p_holm=float(adjusted[k]),
                         reject_holm=bool(adjusted[k] < alpha)))
    return boot, pd.DataFrame(rows)


def beta_bootstrap_statistics(channels, out, n_resamples=100_000, seed=9, alpha=.05):
    """Channel arithmetic means per animal/region, then equal-weight animal inference.

    The three regional means and all three paired contrasts use the same complete
    animal cohort. Holm corrects the contrast p values; CIs remain pointwise.
    """
    required = ['animal', 'brain_area', 'channel', 'beta', 'status']
    if not set(required).issubset(channels.columns):
        raise ValueError(f'Channel table must contain {required}.')
    if channels.duplicated(['animal', 'brain_area', 'channel']).any():
        raise ValueError('Duplicate animal/region/channel identifiers.')
    if not channels.brain_area.isin(COLORS).all():
        raise ValueError('Expected numeric brain regions 1, 2 and 3.')
    valid_mask = (channels.status == 'ok') & np.isfinite(channels.beta)
    good = channels.loc[valid_mask].copy()
    animal_means = good.groupby(['animal', 'brain_area']).agg(
        mean_beta=('beta', 'mean'), n_channels=('beta', 'size')).reset_index()
    areas = list(COLORS)
    wide = animal_means.pivot(index='animal', columns='brain_area', values='mean_beta').reindex(columns=areas)
    wide = wide.dropna().sort_index()
    values = wide.to_numpy(dtype=float)
    boot, comparisons = paired_mean_bootstrap(values, n_resamples, seed, alpha)
    animal_means['included_in_paired_cohort'] = animal_means.animal.isin(wide.index)
    summary = pd.DataFrame(dict(brain_area=areas, n_animals=len(wide),
        mean_beta=values.mean(axis=0), sd_animal_mean_beta=values.std(axis=0, ddof=1),
        ci_low=np.quantile(boot, alpha/2, axis=0), ci_high=np.quantile(boot, 1-alpha/2, axis=0)))
    counts = good[good.animal.isin(wide.index)].groupby('brain_area').size()
    summary['n_channels'] = summary.brain_area.map(counts)
    comparisons.insert(0, 'brain_area_a', [areas[i] for i in comparisons.index_a])
    comparisons.insert(1, 'brain_area_b', [areas[i] for i in comparisons.index_b])
    comparisons = comparisons.drop(columns=['index_a', 'index_b'])
    comparisons['n_animals'] = len(wide)
    comparisons['correction_family_size'] = len(comparisons)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    animal_means.to_csv(out/'beta_animal_region_means.csv', index=False)
    wide.rename(columns=lambda a: f'brain_area_{a}').to_csv(out/'beta_bootstrap_animals.csv')
    summary.to_csv(out/'beta_mean_bootstrap_summary.csv', index=False)
    comparisons.to_csv(out/'beta_mean_bootstrap_comparisons.csv', index=False)
    np.savez_compressed(out/'beta_bootstrap_samples.npz', region_mean_beta=boot, brain_areas=np.array(areas))
    analyzed = channels[required].sort_values(['animal', 'brain_area', 'channel'])
    write_json(out/'beta_bootstrap_config.json', dict(
        within_animal_estimator='Arithmetic mean of converged finite channel beta per animal and region',
        group_estimator='Arithmetic mean of animal means, with equal animal weights',
        bootstrap_unit='Animal; whole rows jointly resampled across all regions',
        method='Two-sided null-centered paired bootstrap-t for mean regional differences',
        ci_method='Uncentered paired percentile bootstrap; pointwise intervals, not multiplicity adjusted',
        correction='Holm step-down across exactly the three regional pairwise comparisons',
        alpha=alpha, confidence_level=1-alpha, n_resamples=n_resamples,
        test_seed=seed, ci_seed=seed+1,
        complete_animals=[int(a) for a in wide.index],
        excluded_incomplete_animals=sorted(int(a) for a in set(channels.animal)-set(wide.index)),
        n_total_channels=len(channels), n_valid_channels=len(good),
        n_channels_in_paired_cohort=int(summary.n_channels.sum()),
        excluded_channel_status_counts={str(k): int(v) for k, v in
            channels.loc[~valid_mask, 'status'].value_counts().items()},
        analyzed_input_sha256=hashlib.sha256(analyzed.to_csv(index=False).encode()).hexdigest(),
        p_value_estimator='(null exceedances + 1) / (n_resamples + 1); approximate Monte Carlo p values',
        assumptions='Independent representative animals, finite contrast variance; inference conditional on saved channel fits',
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))

    ci_label = f'{100*(1-alpha):g}%'
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    jitter = np.linspace(-.09, .09, len(wide))
    for offset, row in zip(jitter, values):
        axes[0].plot(np.array(areas)+offset, row, '-', color='0.8', lw=.7, alpha=.65, zorder=1)
    for i, area in enumerate(areas):
        axes[0].scatter(area+jitter, values[:, i], s=15, alpha=.65, color=COLORS[area], zorder=2)
        row = summary.iloc[i]
        axes[0].errorbar(area, row.mean_beta,
            yerr=[[row.mean_beta-row.ci_low], [row.ci_high-row.mean_beta]],
            fmt='D', color='black', ms=5, capsize=5, lw=2, zorder=3)
    axes[0].set(xticks=areas, xlabel='Brain region', ylabel='Signed mean beta',
                title=f'Mean of animal means; {len(wide)} paired animals\nBlack diamonds: mean and pointwise {ci_label} bootstrap CI')
    axes[1].axvline(0, color='0.6', ls='--', lw=1)
    for k, row in comparisons.iterrows():
        axes[1].errorbar(row.mean_difference, k,
            xerr=[[row.mean_difference-row.ci_low], [row.ci_high-row.mean_difference]],
            fmt='o', color='black', capsize=5)
        axes[1].text(.98, k+.13, f'Holm p={row.p_holm:.3g}',
                     transform=axes[1].get_yaxis_transform(), ha='right', fontsize=9)
    axes[1].set(yticks=range(len(comparisons)),
        yticklabels=[f'{int(r.brain_area_a)} - {int(r.brain_area_b)}' for r in comparisons.itertuples()],
        ylim=(-.4, len(comparisons)-.4), xlabel='Paired mean beta difference',
        title=f'Regional comparisons\nPointwise {ci_label} CI; Holm-corrected bootstrap p')
    fig.tight_layout()
    fig.savefig(out/'beta_mean_bootstrap.png', dpi=160)
    plt.close(fig)
    return dict(summary=summary, comparisons=comparisons, animal_means=animal_means,
                complete_animals=wide)


def _recording_task(arguments):
    with threadpool_limits(limits=1):
        return process_recording(*arguments)


def run(data=DEFAULT_DATA, out=DEFAULT_OUT, resume=True, settings=None, workers=1,
        bootstrap_resamples=100_000, bootstrap_seed=9):
    cfg = dict(SETTINGS if settings is None else settings)
    data, out = Path(data).resolve(), Path(out).resolve()
    sources = []
    for folder in data.glob('*/*'):
        if folder.is_dir() and folder.name.isdigit():
            for area in COLORS:
                source = folder/f'lfp_{area}.npy'
                if source.exists():
                    sources.append((int(folder.name), area, source))
    sources.sort(key=lambda item: item[:2])
    if not sources:
        raise FileNotFoundError(f'No animal LFP files under {data} (expected group/animal/lfp_1.npy).')
    keys = [(animal, area) for animal, area, _ in sources]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate animal/region identifiers across data folders.')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'settings.json', cfg)
    with threadpool_limits(limits=1):
        tasks = [(source, animal, area, out, cfg, resume) for animal, area, source in sources]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                frames = list(pool.map(_recording_task, tasks))
        else:
            frames = [_recording_task(task) for task in tasks]
        channels = pd.concat(frames, ignore_index=True)
        channels.to_csv(out/'channel_fits.csv', index=False)
        animal_area, region = summarize_and_plot(channels, out)
        beta_bootstrap_statistics(channels, out, bootstrap_resamples, bootstrap_seed)
    write_json(out/'provenance.json', dict(data=str(data), output=str(out),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        statsmodels=sm.__version__, pandas=pd.__version__,
        n_channels=len(channels), n_animals=int(channels.animal.nunique()),
        status_counts={str(k): int(v) for k, v in channels.status.value_counts().items()},
        source_files=[str(source) for _, _, source in sources]))
    print(f'Results saved to {out}', flush=True)
    return channels, animal_area, region


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--recompute', action='store_true', help='Ignore per-recording caches.')
    parser.add_argument('--workers', type=int, default=4, help='Independent recording processes (CLI only).')
    parser.add_argument('--statistics-only', action='store_true', help='Bootstrap saved channel fits without reading raw LFP.')
    parser.add_argument('--resamples', type=int, default=100_000)
    parser.add_argument('--seed', type=int, default=9)
    args = parser.parse_args()
    if args.statistics_only:
        result = beta_bootstrap_statistics(pd.read_csv(args.out/'channel_fits.csv'), args.out,
                                           args.resamples, args.seed)
        print(result['summary'].to_string(index=False))
        print(result['comparisons'].to_string(index=False))
    else:
        run(args.data, args.out, resume=not args.recompute, workers=args.workers,
            bootstrap_resamples=args.resamples, bootstrap_seed=args.seed)
