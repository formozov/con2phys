"""Exploratory conditional, time-domain Granger connectivity for regions 1-3.

LFP and spike counts are aligned in non-overlapping bins. Spike results are
linear population-count predictability, NOT point-process/synaptic causality.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.multitest import multipletests
from scipy.signal import detrend
from scipy.stats import f as f_distribution


def fit_directional_epoch(data, names, lag_bins=10, diagnostic_alpha=.05):
    """One multivariate VAR; source exclusion conditions on all other signals.

    GC = log(restricted residual SSE / full residual SSE), on identical rows.
    Nominal p-values use the statsmodels VAR Granger F-test. They require a
    suitable stationary linear model and approximately white innovations.
    """
    x = np.asarray(data, dtype=float)
    p = int(lag_bins)
    if x.ndim != 2 or x.shape[1] != len(names) or p != lag_bins or p < 1:
        raise ValueError("Invalid data dimensions or lag_bins.")
    if len(x) < 10 * (1 + x.shape[1] * p):
        raise ValueError("Too few bins: require at least 10 rows per coefficient.")
    if not np.isfinite(x).all() or np.any(np.std(x, axis=0) == 0):
        raise ValueError("Non-finite or constant signal in epoch.")
    # Remove within-epoch linear drift and standardize (GC is scale invariant).
    x = detrend(x, axis=0, type="linear")
    if np.any(np.std(x, axis=0) < 1e-12):
        raise ValueError("Signal is constant after detrending.")
    x /= np.std(x, axis=0)
    model = VAR(pd.DataFrame(x, columns=names)).fit(p, trend="c")
    stable = bool(model.is_stable())
    adf_p = [adfuller(x[:, j], maxlag=p, autolag=None, regression="c")[1]
             for j in range(x.shape[1])]
    # Failure to reject a unit root is a warning, not proof of nonstationarity.
    adf_pass = bool(np.all(np.asarray(adf_p) < diagnostic_alpha))
    white_p = float(model.test_whiteness(nlags=2*p+5, adjusted=True).pvalue)
    qualified = stable and adf_pass and white_p >= diagnostic_alpha
    n, k = x.shape
    design = np.column_stack([np.ones(n-p)] +
                             [x[p-lag:n-lag] for lag in range(1, p+1)])
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Rank-deficient VAR design.")
    # For one target equation, the relevant block of statsmodels' Kronecker
    # coefficient covariance is sigma[target,target] * inv(Z.T @ Z). Compute
    # it once. The nested-OLS identity gives the same restricted/full SSE ratio
    # without refitting a restricted model for every source.
    gram_inverse = np.linalg.inv(design.T @ design)
    params = np.asarray(model.params)
    variance = np.diag(np.asarray(model.sigma_u))
    rows = []
    for source in range(k):
        indices = 1 + source + np.arange(p)*k
        covariance = gram_inverse[np.ix_(indices, indices)]
        for target in range(k):
            if source == target:
                continue
            beta = params[indices, target]
            wald = max(0., float(beta @ np.linalg.solve(covariance * variance[target], beta)))
            f_stat = wald / p
            # Match statsmodels VAR test_causality's system denominator df.
            p_value = float(f_distribution.sf(f_stat, p, k * model.df_resid))
            rows.append(dict(source_signal=names[source], target_signal=names[target],
                             GC=float(np.log1p(wald / model.df_resid)),
                             F=f_stat, p_nominal=p_value,
                             stable=stable, adf_pass=adf_pass,
                             max_adf_p=float(max(adf_p)), whiteness_p=white_p,
                             inference_qualified=qualified))
    return rows


def summarize_directional_edges(edges, alpha=.05):
    """Apply one global BH family; retain both all-fit and qualified medians.

    When present, cohort_eligible gates the BH family. Descriptive rows are
    retained even when cohort-ineligible or diagnostically unqualified.
    """
    edges = edges.copy()
    if edges.empty:
        return edges, pd.DataFrame()
    edges['q_BH'] = np.nan
    edges['significant_BH'] = False
    valid = edges.inference_qualified & np.isfinite(edges.p_nominal)
    if 'cohort_eligible' in edges:
        valid &= edges.cohort_eligible
    if valid.any():
        reject, q, _, _ = multipletests(edges.loc[valid, 'p_nominal'], alpha=alpha, method='fdr_bh')
        edges.loc[valid, 'q_BH'] = q
        edges.loc[valid, 'significant_BH'] = reject
    keys = ['num_rec','modality','source_signal','target_signal','source_region','target_region']
    summary = edges.groupby(keys).agg(
        median_GC=('GC','median'), n_epochs=('GC','size'),
        n_qualified=('inference_qualified','sum'),
        n_significant=('significant_BH','sum')).reset_index()
    qualified = edges.loc[edges.inference_qualified].groupby(keys).GC.median().rename('qualified_median_GC')
    summary = summary.merge(qualified.reset_index(), on=keys, how='left')
    summary['qualified_fraction'] = summary.n_qualified / summary.n_epochs
    summary['fraction_significant_qualified'] = summary.n_significant / summary.n_qualified.replace(0, np.nan)
    return edges, summary


def median_lfp_channels(raw, chunk_samples=32768):
    """Exact channel median with bounded temporary memory for long recordings."""
    if raw.ndim == 1:
        return np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[0] == 0:
        raise ValueError('LFP must be samples or channels x samples.')
    result = np.empty(raw.shape[1], dtype=float)
    for start in range(0, raw.shape[1], chunk_samples):
        result[start:start+chunk_samples] = np.median(raw[:, start:start+chunk_samples], axis=0)
    return result


def calculate_directional_connectivity(dataset_folder, recordings=None, fs=500.,
        bin_seconds=.010, lag_bins=10, epoch_seconds=60., max_epochs=None,
        spike_time_scale=1., spike_time_offsets=None, alpha=.05,
        output_folder=None, workers=1):
    """Conditional Granger connectivity per recording and nonoverlapping epoch.

    Three models: 3 LFPs, 3 regional pooled spike-count trains, and a joint
    6-signal model. Mixed-model outputs retain cross-region spikes->LFP AND
    LFP->spikes (12 edges). Same-region mixed edges are not exported.

    LFP: channel median, then mean within each bin (boxcar low-pass), no
    zero-phase temporal filtering. Spike counts use precisely the same bins.
    This binning loses fast dynamics; default 10 ms bins and 10 lags examine
    predictive history from 10 to 100 ms. It is not a frequency-band GC.
    Choose bin/lag/epoch settings a priori and check sensitivity.

    Full-recording spike bounds must fit LFP time bounds, with a shared zero,
    for the spike and mixed models. LFP-only models remain available when
    spike alignment/metadata fails. Exclusions are reported per modality.
    Offsets are ADDED in seconds after scaling and require known metadata.
    Bounds checks do not establish synchronization. No automatic realignment.

    BH correction is across all inference-qualified exported tests in THIS
    function call. Epochs are not independent animals. No group-level p-value.
    Unqualified fits retain descriptive GC but receive no q-value/rejection.
    """
    root = Path(dataset_folder)
    scalars = [fs, bin_seconds, epoch_seconds, spike_time_scale]
    if not np.isfinite(scalars).all() or min(scalars) <= 0 or not 0 < alpha < 1:
        raise ValueError("Positive finite timing parameters and 0 < alpha < 1 required.")
    if int(lag_bins) != lag_bins or lag_bins < 1:
        raise ValueError("lag_bins must be a positive integer.")
    if max_epochs is not None and (int(max_epochs) != max_epochs or max_epochs < 1):
        raise ValueError("max_epochs must be None or a positive integer.")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer.')
    samples_per_bin = int(round(fs * bin_seconds))
    if samples_per_bin < 1 or not np.isclose(samples_per_bin, fs * bin_seconds):
        raise ValueError("bin_seconds * fs must be a positive integer.")
    bins_per_epoch = int(round(epoch_seconds/bin_seconds))
    if not np.isclose(bins_per_epoch, epoch_seconds/bin_seconds):
        raise ValueError("epoch_seconds must be an integer multiple of bin_seconds.")
    offsets = {str(k): float(v) for k, v in (spike_time_offsets or {}).items()}
    recs = (sorted([p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()],
                   key=int) if recordings is None else [str(r) for r in recordings])
    if not recs:
        raise ValueError("No recordings found.")
    if len(set(recs)) != len(recs):
        raise ValueError('Recording IDs must be unique.')
    rows, qc = [], []
    for rec in recs:
        print(f"Recording {rec}", flush=True)
        try:
            folder = root/rec
            if not (folder/'lfp_1.npy').exists():
                folder = folder/rec
            traces = []
            for area in (1, 2, 3):
                raw = np.load(folder/f'lfp_{area}.npy', mmap_mode='r')
                if raw.ndim not in (1, 2):
                    raise ValueError("LFP must be samples or channels x samples.")
                traces.append(median_lfp_channels(raw))
            if len({len(t) for t in traces}) != 1:
                raise ValueError("Unequal LFP lengths; align explicitly first.")
            n = len(traces[0])
            nbins = n//samples_per_bin
            lf = np.column_stack([t[:nbins*samples_per_bin].reshape(
                                  nbins, samples_per_bin).mean(axis=1) for t in traces])
            sp = None
            try:
                times = np.asarray(np.load(folder/'spikes.npy'), dtype=float).ravel()
                times = times*spike_time_scale + offsets.get(rec, 0.)
                clusters = np.load(folder/'clusters.npy').ravel()
                # This pickle must come from your trusted local dataset.
                meta = np.load(folder/'brain_area.npy', allow_pickle=True).item()
                ids, areas = np.asarray(meta['cluster_id']).ravel(), np.asarray(meta['brain_area']).ravel()
                if (len(ids) != len(areas) or len(set(ids)) != len(ids)
                        or not np.isin(areas, (1,2,3)).all()
                        or not np.isin(clusters, ids).all()):
                    raise ValueError('Invalid cluster-to-region mapping.')
                if len(times) != len(clusters) or not len(times) or not np.isfinite(times).all():
                    raise ValueError('Invalid spike arrays.')
                if times.min() < 0 or times.max() >= n/fs:
                    raise ValueError(f'Spikes {times.min():.3f}--{times.max():.3f} s '
                                     f'incompatible with LFP 0--{n/fs:.3f} s.')
                counts = []
                for area in (1, 2, 3):
                    s = times[np.isin(clusters, ids[areas.astype(int) == area])]
                    indices = np.floor(s*fs/samples_per_bin).astype(int)
                    counts.append(np.bincount(indices[indices < nbins], minlength=nbins))
                sp = np.column_stack(counts).astype(float)
            except (ValueError, OSError, KeyError) as exc:
                for modality in ('spike-spike', 'spike-LFP'):
                    qc.append(dict(num_rec=rec, modality=modality, status='excluded', reason=str(exc)))
            nepochs = nbins//bins_per_epoch
            if max_epochs is not None:
                nepochs = min(nepochs, int(max_epochs))
            if nepochs < 1:
                raise ValueError("No complete epoch available.")
            jobs = []
            for epoch in range(nepochs):
                sl = slice(epoch*bins_per_epoch, (epoch+1)*bins_per_epoch)
                models = [("LFP-LFP", lf[sl], ['LFP1','LFP2','LFP3'])]
                if sp is not None:
                    models.extend([('spike-spike', sp[sl], ['spikes1','spikes2','spikes3']),
                                   ('spike-LFP', np.column_stack([lf[sl], sp[sl]]),
                                    ['LFP1','LFP2','LFP3','spikes1','spikes2','spikes3'])])
                for modality, values, names in models:
                    jobs.append((epoch, modality, values, names))

            def fit_job(job):
                epoch, modality, values, names = job
                epoch_rows = []
                try:
                    fitted = fit_directional_epoch(values, names, lag_bins, alpha)
                    for row in fitted:
                        source, target = row['source_signal'], row['target_signal']
                        if modality == 'spike-LFP' and (
                                source[:-1] == target[:-1] or source[-1] == target[-1]):
                            continue
                        epoch_rows.append(dict(num_rec=rec, epoch=epoch,
                            start_s=epoch*epoch_seconds, end_s=(epoch+1)*epoch_seconds,
                            modality=modality, source_region=int(source[-1]), target_region=int(target[-1]),
                            bin_seconds=bin_seconds, lag_bins=lag_bins, **row))
                    first = fitted[0]
                    check = dict(num_rec=rec, epoch=epoch, modality=modality,
                        status='ok' if first['inference_qualified'] else 'diagnostic_warning',
                        stable=first['stable'], adf_pass=first['adf_pass'],
                        max_adf_p=first['max_adf_p'], whiteness_p=first['whiteness_p'], reason='')
                except (ValueError, np.linalg.LinAlgError) as exc:
                    check = dict(num_rec=rec, epoch=epoch, modality=modality, status='excluded', reason=str(exc))
                return epoch_rows, check

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for epoch_rows, check in pool.map(fit_job, jobs):
                    rows.extend(epoch_rows)
                    qc.append(check)
        except (ValueError, OSError, KeyError) as exc:
            warnings.warn(f"Recording {rec} excluded: {exc}", stacklevel=2)
            qc.append(dict(num_rec=rec, status='excluded', reason=str(exc)))
    edges, summary = summarize_directional_edges(pd.DataFrame(rows), alpha)
    results = dict(edges=edges, per_recording=summary, qc=pd.DataFrame(qc))
    if output_folder is not None:
        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)
        for key, table in results.items():
            table.to_csv(out/f'{key}.csv', index=False)
    return results


def plot_directional_connectivity(results):
    """Median descriptive GC: rows are source regions, columns targets.

    Each recording gets equal weight after taking its median across epochs.
    These matrices include diagnostic-warning epochs; inspect QC before use.
    """
    import matplotlib.pyplot as plt
    table = results['per_recording']
    if table.empty:
        raise ValueError("No estimates; inspect QC.")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5), constrained_layout=True)
    combinations = [('LFP-LFP','LFP','LFP'), ('spike-spike','spikes','spikes'),
                    ('spike-LFP','spikes','LFP'), ('spike-LFP','LFP','spikes')]
    for ax, (modality, source_type, target_type) in zip(axes, combinations):
        sub = table[(table.modality == modality) &
                    table.source_signal.str.startswith(source_type) &
                    table.target_signal.str.startswith(target_type)]
        matrix = np.full((3,3), np.nan)
        for (s,t), value in sub.groupby(['source_region','target_region']).median_GC.mean().items():
            matrix[int(s)-1,int(t)-1] = value
        im = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, cmap='viridis')
        for (i,j), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                ax.text(j,i,f'{value:.3g}',ha='center',va='center',
                        bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set(xticks=range(3),yticks=range(3),xticklabels=[1,2,3],yticklabels=[1,2,3],
               xlabel='Target region',ylabel='Source region',title=f'{source_type} -> {target_type}')
        fig.colorbar(im,ax=ax,shrink=.75,label='Conditional GC (log variance ratio)')
    return fig
