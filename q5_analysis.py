"""Q5 implementation, embedded in full in Q5.ipynb by build_q5_notebook.py."""
# %% Imports and configuration
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass, asdict
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.signal import resample_poly, butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata, norm
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from IPython.display import display, Markdown


@dataclass(frozen=True)
class Settings:
    fs: float = 500.0
    bin_ms: int = 20
    epoch_s: int = 60
    features_per_modality: int = 3
    matched_units: int = 5
    matched_channels: int = 5
    subsets: int = 10
    surrogates: int = 19
    min_shift_s: float = 5.0
    bootstrap: int = 10000
    seed: int = 5


PAIRS = ('1-2', '1-3', '2-3')
MODALITIES = ('Spikes', 'LFP', 'Joint spikes + LFP')
DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = Path('q5_results')


# %% Multivariate mutual information and scientific checks
def gaussian_scores(x):
    """Average ranks preserve ties; columns are variables, rows are time bins."""
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) < 20:
        raise ValueError('Need a finite samples-by-features array.')
    z = norm.ppf((rankdata(x, axis=0, method='average') - 0.5) / len(x))
    z -= z.mean(axis=0)
    scale = z.std(axis=0, ddof=1)
    if np.any(scale < 1e-10):
        raise ValueError('Constant feature.')
    return z / scale


def population_scores(x, dimensions):
    """Standardized within-area PCA; no information from the other area."""
    x = np.asarray(x, float)
    x = x - x.mean(axis=0)
    sd = x.std(axis=0, ddof=1)
    # Silent neurons contribute zero centered variance. They do not invalidate
    # the other neurons: only the retained population rank must be sufficient.
    x /= np.where(sd < 1e-10, 1., sd)
    values, vectors = np.linalg.eigh(x.T @ x / (len(x) - 1))
    if values[-dimensions] < 1e-8:
        raise ValueError('Insufficient within-area rank.')
    return gaussian_scores(x @ vectors[:, -dimensions:])


def logdet(c):
    sign, value = np.linalg.slogdet(c)
    if sign <= 0 or not np.isfinite(value):
        raise ValueError('Singular covariance; MI is not estimable.')
    return value


def mi_from_cov(cx, cy, cxy):
    """Gaussian-copula log-determinant estimate in bits, without clipping."""
    joint = np.block([[cx, cxy], [cxy.T, cy]])
    return (logdet(cx) + logdet(cy) - logdet(joint)) / (2 * np.log(2))


def gcmi(x, y):
    x, y = gaussian_scores(x), gaussian_scores(y)
    if len(x) != len(y):
        raise ValueError('Signals must share their time bins.')
    denom = len(x) - 1
    return mi_from_cov(x.T @ x / denom, y.T @ y / denom, x.T @ y / denom)


def coupling_scores(x, y, shifts, dimensions):
    """Shift the whole area vector together; retain within-area dependence."""
    denom = len(x) - 1
    cx, cy = x.T @ x / denom, y.T @ y / denom
    slices = (np.arange(dimensions), np.arange(dimensions, 2 * dimensions),
              np.arange(2 * dimensions))
    observed, nulls = [], [[] for _ in slices]
    # Shifts leave the two within-area covariance matrices unchanged.
    blocks = []
    for inds in slices:
        ix = np.ix_(inds, inds)
        blocks.append((ix, cx[ix], cy[ix], logdet(cx[ix]) + logdet(cy[ix])))

    def estimates(cross):
        values = []
        for ix, xx, yy, offset in blocks:
            xy = cross[ix]
            dim = len(xx)
            joint = np.empty((2*dim, 2*dim))
            joint[:dim, :dim], joint[dim:, dim:] = xx, yy
            joint[:dim, dim:], joint[dim:, :dim] = xy, xy.T
            values.append((offset - logdet(joint)) / (2*np.log(2)))
        return values

    cross = x.T @ y / denom
    observed = estimates(cross)
    for shift in shifts:
        cross = x.T @ np.roll(y, int(shift), axis=0) / denom
        for j, value in enumerate(estimates(cross)):
            nulls[j].append(value)
    return [(raw, float(np.mean(null))) for raw, null in zip(observed, nulls)]


def scientific_checks():
    rng = np.random.default_rng(105)
    x = rng.normal(size=(30000, 2))
    rho = .65
    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=x.shape)
    expected = -np.log2(1 - rho**2)  # Two independent correlated dimensions.
    assert abs(gcmi(x, y) - expected) < .04
    assert abs(gcmi(x, y) - gcmi(y, x)) < 1e-10
    assert abs(gcmi(x, rng.normal(size=x.shape))) < .003
    assert abs(gcmi(np.exp(x), y) - gcmi(x, y)) < 1e-10
    # Shared dependence only in feature 2 must be detected by a vector estimator.
    y2 = rng.normal(size=x.shape)
    y2[:, 1] = .8 * x[:, 1] + .6 * y2[:, 1]
    assert gcmi(x, y2) > .65 and abs(gcmi(x[:, :1], y2[:, :1])) < .003
    try:
        gcmi(np.ones((100, 2)), np.ones((100, 2)))
    except ValueError:
        pass
    else:
        raise AssertionError('Constant inputs must fail.')
    # Circular shifts should remove coupling from correlated white-noise vectors.
    z = np.column_stack([gaussian_scores(x), gaussian_scores(rng.normal(size=x.shape))])
    w = np.column_stack([gaussian_scores(y), gaussian_scores(rng.normal(size=x.shape))])
    raw, null = coupling_scores(z, w, [301, 700, 1100], 2)[0]
    assert raw > .7 and abs(null) < .003
    print('Scientific checks passed: multivariate Gaussian MI, symmetry, independence,')
    print('monotone invariance, second-feature dependence, constant-input and shift controls.')


# %% Input audit and aligned feature preparation
def sha256(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def audit_inputs(data, out):
    # The supplied mouse 12 has both a top-level LFP copy and a nested recording.
    # Prefer the complete nested recording, as in the other question notebooks.
    folders = []
    for base in sorted((p for p in Path(data).iterdir() if p.is_dir() and p.name.isdigit()),
                       key=lambda p: int(p.name)):
        nested = base / base.name
        folder = nested if (nested / 'lfp_1.npy').exists() else base
        if (folder / 'lfp_1.npy').exists():
            folders.append(folder)
    if not folders or len({p.name for p in folders}) != len(folders):
        raise ValueError('Need unique numeric recording folders.')
    manifest, qc = [], []
    for folder in folders:
        rec = int(folder.name)
        hashes, lengths = [], []
        for name in ('lfp_1.npy', 'lfp_2.npy', 'lfp_3.npy',
                     'spikes.npy', 'clusters.npy', 'brain_area.npy'):
            path = folder / name
            stat = path.stat()
            digest = sha256(path)
            manifest.append(dict(mouse=rec, file=name, bytes=stat.st_size,
                                 mtime_ns=stat.st_mtime_ns, sha256=digest,
                                 path=str(path.resolve())))
            if name.startswith('lfp'):
                raw = np.load(path, mmap_mode='r')
                if raw.ndim != 2:
                    raise ValueError(f'{path}: expected channels by samples.')
                lengths.append(raw.shape[-1])
                hashes.append(digest)
        t = np.load(folder / 'spikes.npy').ravel()
        duration = min(lengths) / 500.
        n_bad = int(np.count_nonzero(~np.isfinite(t) | (t < 0) | (t >= duration)))
        qc.append(dict(mouse=rec, folder=str(folder), duration_s=duration,
                       equal_lfp_lengths=len(set(lengths)) == 1,
                       spike_min_s=float(t.min()), spike_max_s=float(t.max()),
                       out_of_clock_spikes=n_bad, lfp_identity=':'.join(hashes)))
        print(f'Audited mouse {rec}', flush=True)
    qc = pd.DataFrame(qc)
    duplicate = qc.lfp_identity.duplicated(keep=False)
    qc['duplicate_lfp'] = duplicate
    # Conservative common cohort for all three modalities: exclude every ambiguous member.
    qc['eligible'] = (~duplicate & qc.equal_lfp_lengths & (qc.out_of_clock_spikes == 0))
    qc['reason'] = [('; '.join(reason for flag, reason in (
        (r.duplicate_lfp, 'identical LFP input in another recording'),
        (not r.equal_lfp_lengths, 'unequal LFP lengths'),
        (r.out_of_clock_spikes > 0, 'spikes outside the LFP observation clock')) if flag))
        for r in qc.itertuples()]
    pd.DataFrame(manifest).to_csv(out / 'input_manifest.csv', index=False)
    qc.to_csv(out / 'recording_qc.csv', index=False)
    return qc


def prepare_recording(folder, s):
    if s.fs != 500 or s.bin_ms != 20:
        raise ValueError('This preprocessing uses the verified 500-Hz clock and 20-ms bins.')
    folder = Path(folder)
    rec = int(folder.name)
    rng = np.random.default_rng(np.random.SeedSequence([s.seed, rec]))
    arrays = {a: np.load(folder / f'lfp_{a}.npy', mmap_mode='r') for a in (1, 2, 3)}
    n_raw = arrays[1].shape[-1]
    samples_per_bin = int(s.fs * s.bin_ms / 1000)
    n_bins = n_raw // samples_per_bin
    times = np.load(folder / 'spikes.npy').ravel()
    clusters = np.load(folder / 'clusters.npy').ravel()
    meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
    ids, areas = np.asarray(meta['cluster_id']).ravel(), np.asarray(meta['brain_area']).ravel()
    if len(ids) != len(areas) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid cluster-to-area mapping.')
    if len(times) != len(clusters) or not np.isin(clusters, ids).all():
        raise ValueError('Spikes/clusters do not match the area metadata.')
    if not np.isin(areas, [1, 2, 3]).all():
        raise ValueError('Unexpected brain-area label.')
    if not np.isfinite(times).all() or times.min() < 0 or times.max() >= n_raw / s.fs:
        raise ValueError('Spike clock is inconsistent with LFP.')
    spikes, lfps, selections, unit_qc = {}, {}, [], []
    sos = butter(4, [1., 20.], btype='bandpass', fs=50., output='sos')
    for area in (1, 2, 3):
        counts, active_ids = [], []
        # At least 100 spikes in the common recording interval; select without cross-area scores.
        for cid in ids[areas == area]:
            t = times[clusters == cid]
            t = t[t < n_bins * .020]
            use = len(t) >= 100
            unit_qc.append(dict(mouse=rec, area=area, cluster_id=int(cid),
                                n_spikes=len(t), eligible=use))
            if use:
                bins = np.floor(t / .020).astype(int)
                counts.append(np.bincount(bins, minlength=n_bins))
                active_ids.append(cid)
        if len(counts) < s.matched_units or arrays[area].shape[0] < s.matched_channels:
            raise ValueError(f'Area {area}: insufficient units or channels for matching.')
        # Stabilize count variance and smooth by 20 ms; PCA scores are continuous summaries.
        spikes[area] = gaussian_filter1d(np.sqrt(np.asarray(counts).T + 3/8),
                                        sigma=1., axis=0).astype(np.float32)
        chosen = []
        for subset in range(s.subsets):
            units = np.sort(rng.choice(len(counts), s.matched_units, replace=False))
            channels = np.sort(rng.choice(arrays[area].shape[0], s.matched_channels, replace=False))
            chosen.append((units, channels))
            selections.append(dict(mouse=rec, area=area, subset=subset,
                                   cluster_ids=json.dumps([int(active_ids[u]) for u in units]),
                                   channels=json.dumps(channels.tolist())))
        selected_channels = np.unique(np.concatenate([c for _, c in chosen]))
        traces = {}
        # Process one channel at a time so a full raw LFP array is never copied into RAM.
        for channel in selected_channels:
            raw = np.asarray(arrays[area][channel], float)
            if not np.isfinite(raw).all() or raw.std() == 0:
                raise ValueError(f'Area {area}, channel {channel}: invalid LFP.')
            down = resample_poly(raw, 1, samples_per_bin)[:n_bins]
            traces[int(channel)] = sosfiltfilt(sos, down).astype(np.float32)
        lfps[area] = [(u, np.column_stack([traces[int(c)] for c in channels]))
                      for u, channels in chosen]
    return spikes, lfps, selections, unit_qc, n_bins


# %% Within-mouse estimation with temporal surrogate controls
def analyze_recording(folder, s):
    spikes, lfps, selections, unit_qc, n_bins = prepare_recording(folder, s)
    rec = int(Path(folder).name)
    n_epoch = round(s.epoch_s * 1000 / s.bin_ms)
    # Two seconds at recording edges are omitted to limit filtering transients.
    edge = round(2 * 1000 / s.bin_ms)
    starts = np.arange(edge, n_bins - edge - n_epoch + 1, n_epoch)
    if len(starts) < 10:
        raise ValueError('Fewer than ten complete 60-second epochs.')
    rng = np.random.default_rng(np.random.SeedSequence([s.seed, rec, 100]))
    scores, epoch_qc = [], []
    minimum_shift = round(s.min_shift_s * 1000 / s.bin_ms)
    for epoch, start in enumerate(starts):
        shifts = rng.integers(minimum_shift, n_epoch - minimum_shift + 1, s.surrogates)
        segment = slice(start, start + n_epoch)
        for subset in range(s.subsets):
            spike_vectors = {}
            for variant in ('primary', 'LFP common-mode removed'):
                try:
                    vectors = {}
                    for area in (1, 2, 3):
                        units, trace = lfps[area][subset]
                        if area not in spike_vectors:
                            spike_vectors[area] = population_scores(spikes[area][segment][:, units], s.features_per_modality)
                        sp = spike_vectors[area]
                        lf = trace[segment].astype(float)
                        if variant != 'primary':
                            lf -= lf.mean(axis=1, keepdims=True)
                        lf = population_scores(lf, s.features_per_modality)
                        vectors[area] = np.column_stack([sp, lf])
                    local = []
                    for a, b in combinations((1, 2, 3), 2):
                        estimates = coupling_scores(vectors[a], vectors[b], shifts, s.features_per_modality)
                        for modality, (raw, null) in zip(MODALITIES, estimates):
                            local.append(dict(mouse=rec, epoch=epoch, subset=subset,
                                              variant=variant, modality=modality, pair=f'{a}-{b}',
                                              raw_mi_bits=raw, null_mi_bits=null,
                                              excess_mi_bits=raw-null))
                    scores.extend(local)
                    epoch_qc.append(dict(mouse=rec, epoch=epoch, subset=subset, variant=variant,
                                         start_s=start*s.bin_ms/1000, status='ok', reason=''))
                except ValueError as exc:
                    # Atomic three-pair inclusion; a failed area never changes pair coverage.
                    epoch_qc.append(dict(mouse=rec, epoch=epoch, subset=subset, variant=variant,
                                         start_s=start*s.bin_ms/1000, status='excluded', reason=str(exc)))
    return pd.DataFrame(scores), pd.DataFrame(epoch_qc), selections, unit_qc, len(starts)


# %% Paired mouse-level statistics
def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def exact_signflip(d):
    d = np.asarray(d, float)
    if not 2 <= len(d) <= 22:
        raise ValueError('Exact mouse inference requires 2 to 22 mice.')
    observed, count = abs(d.mean()), 0
    for start in range(0, 2**len(d), 4096):
        bits = np.arange(start, min(start+4096, 2**len(d)), dtype=np.uint64)
        signs = 2*((bits[:, None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)-1
        count += np.count_nonzero(abs((signs*d).mean(axis=1)) >= observed - 1e-12)
    return count / 2**len(d)


def summarize(scores, epoch_qc, s):
    # First average subsets within epoch; then average epochs within each mouse.
    keys = ['mouse', 'variant', 'modality', 'pair']
    epochs = scores.groupby(keys + ['epoch'], as_index=False).agg(
        raw_mi_bits=('raw_mi_bits', 'mean'), null_mi_bits=('null_mi_bits', 'mean'),
        excess_mi_bits=('excess_mi_bits', 'mean'), valid_subsets=('subset', 'nunique'))
    # Require >=80% of the planned subsets in every retained epoch.
    epochs = epochs.loc[epochs.valid_subsets >= np.ceil(.8*s.subsets)]
    mice = epochs.groupby(keys, as_index=False).agg(
        raw_mi_bits=('raw_mi_bits', 'mean'), null_mi_bits=('null_mi_bits', 'mean'),
        excess_mi_bits=('excess_mi_bits', 'mean'), n_epochs=('epoch', 'nunique'))
    attempted = epoch_qc.groupby(['mouse', 'variant']).epoch.nunique()
    mice['attempted_epochs'] = [attempted.loc[(r.mouse, r.variant)] for r in mice.itertuples()]
    mice['coverage'] = mice.n_epochs / mice.attempted_epochs
    mice = mice.loc[(mice.n_epochs >= 10) & (mice.coverage >= .8)].copy()
    summary, comparisons, rankings = [], [], []
    rng = np.random.default_rng(s.seed)
    for variant, frame in mice.groupby('variant'):
        # One common complete cohort across all modalities and all three pairs.
        complete = frame.groupby('mouse').size()
        complete = complete.index[complete == len(PAIRS)*len(MODALITIES)]
        frame = frame.loc[frame.mouse.isin(complete)]
        if len(complete) < 3:
            continue
        resamples = rng.integers(0, len(complete), (s.bootstrap, len(complete)))
        first_comparison = len(comparisons)
        for modality in MODALITIES:
            part = frame.loc[frame.modality == modality]
            wide = part.pivot(index='mouse', columns='pair', values='excess_mi_bits').loc[complete, list(PAIRS)]
            values = wide.to_numpy()
            boot = values[resamples].mean(axis=1)
            means = values.mean(axis=0)
            winner = int(np.argmax(means))
            rankings.append(dict(variant=variant, modality=modality, largest_mean_pair=PAIRS[winner],
                                 n_mice=len(complete), mice=json.dumps([int(v) for v in complete])))
            for j, pair in enumerate(PAIRS):
                lo, hi = np.quantile(boot[:, j], [.025, .975])
                raw = part.loc[part.pair == pair]
                summary.append(dict(variant=variant, modality=modality, pair=pair, n_mice=len(complete),
                                    mean_excess_mi_bits=means[j], ci95_low=lo, ci95_high=hi,
                                    mean_raw_mi_bits=raw.raw_mi_bits.mean(),
                                    mean_null_mi_bits=raw.null_mi_bits.mean(),
                                    bootstrap_best_fraction=float(np.mean(np.argmax(boot, axis=1) == j))))
            for a, b in combinations(range(3), 2):
                d = values[:, a] - values[:, b]
                lo, hi = np.quantile(boot[:, a]-boot[:, b], [.025, .975])
                comparisons.append(dict(variant=variant, modality=modality, pair_a=PAIRS[a], pair_b=PAIRS[b],
                                        n_mice=len(complete), mean_difference_bits=d.mean(),
                                        ci95_low=lo, ci95_high=hi, p_raw=exact_signflip(d)))
        # Nine comparisons: three pair contrasts in each of three modalities.
        adjusted = holm([r['p_raw'] for r in comparisons[first_comparison:]])
        for row, p in zip(comparisons[first_comparison:], adjusted):
            row['p_holm'] = p
    return mice, pd.DataFrame(summary), pd.DataFrame(comparisons), pd.DataFrame(rankings), epochs


# %% Results, figure, and evidence-based answer
def answer_text(summary, comparisons, rankings):
    lines = []
    for modality in MODALITIES:
        primary = summary.loc[(summary.variant == 'primary') & (summary.modality == modality)]
        if primary.empty:
            lines.append(f'**{modality}:** insufficient eligible mice for a comparison.')
            continue
        best = primary.sort_values('mean_excess_mi_bits', ascending=False).iloc[0]
        contrasts = comparisons.loc[(comparisons.variant == 'primary') & (comparisons.modality == modality)]
        supported = []
        for other in set(PAIRS) - {best.pair}:
            row = contrasts.loc[((contrasts.pair_a == best.pair) & (contrasts.pair_b == other)) |
                                ((contrasts.pair_b == best.pair) & (contrasts.pair_a == other))].iloc[0]
            signed_difference = row.mean_difference_bits * (1 if row.pair_a == best.pair else -1)
            supported.append(row.p_holm < .05 and signed_difference > 0)
        support = ('higher than both alternatives after Holm correction' if all(supported)
                   else 'the largest mean, without a uniquely supported winner after Holm correction')
        lines.append(f'**{modality}: area {best.pair}** has {best.mean_excess_mi_bits:.4f} bits '
                     f'of excess MI (pointwise 95% mouse-bootstrap CI '
                     f'{best.ci95_low:.4f} to {best.ci95_high:.4f}; n={int(best.n_mice)} mice); {support}.')
    primary = rankings.loc[rankings.variant == 'primary']
    if len(primary) == 3:
        if primary.largest_mean_pair.nunique() == 1:
            lines.append(f'All three representations have the same descriptive maximum: '
                         f'**areas {primary.largest_mean_pair.iloc[0]}**. '
                         'Use the tests above to distinguish that ranking from a statistically resolved winner.')
        else:
            lines.append('The strongest pair depends on the representation; the data do not give '
                         'one common descriptive winner across spikes, LFPs, and their joint vectors.')
    sensitivity = rankings.loc[rankings.variant != 'primary']
    for row in sensitivity.itertuples():
        lines.append(f'Common-mode-removal sensitivity, {row.modality}: largest mean for areas '
                     f'{row.largest_mean_pair}.')
    return '\n\n'.join(lines)


def plot_results(mice, summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    colors = ('#287C8E', '#BB6D35', '#7556A6')
    for ax, modality, color in zip(axes, MODALITIES, colors):
        frame = mice.loc[(mice.variant == 'primary') & (mice.modality == modality)]
        wide = frame.pivot(index='mouse', columns='pair', values='excess_mi_bits').reindex(columns=PAIRS).dropna()
        for _, row in wide.iterrows():
            ax.plot(range(3), row, color='0.65', alpha=.45, lw=.8, marker='o', ms=2)
        rows = summary.loc[(summary.variant == 'primary') & (summary.modality == modality)].set_index('pair').loc[list(PAIRS)]
        means = rows.mean_excess_mi_bits.to_numpy()
        ax.errorbar(range(3), means, yerr=np.vstack([means-rows.ci95_low, rows.ci95_high-means]),
                    fmt='o', color=color, capsize=5, lw=2, ms=7)
        ax.axhline(0, color='0.4', lw=.7, ls='--')
        ax.set(xticks=range(3), xticklabels=PAIRS, xlabel='Area pair',
               ylabel='Excess multivariate MI (bits)', title=modality)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'connectivity.png', dpi=170)
    plt.show()
    return fig


def run_analysis(data=DATA, out=OUT, s=Settings()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scientific_checks()
    qc = audit_inputs(data, out)
    all_scores, all_qc, all_selections, all_units = [], [], [], []
    with threadpool_limits(limits=1):
        for row in qc.loc[qc.eligible].itertuples():
            started = time.time()
            print(f'Analyzing mouse {row.mouse}...', flush=True)
            try:
                score, eqc, selections, units, attempted = analyze_recording(row.folder, s)
                if score.empty:
                    raise ValueError('No valid MI estimates.')
                all_scores.append(score)
                all_qc.append(eqc)
                all_selections.extend(selections)
                all_units.extend(units)
                score.to_csv(out / f'mouse_{row.mouse}_scores.csv', index=False)
                print(f'  {attempted} epochs; {time.time()-started:.1f} seconds', flush=True)
            except (ValueError, OSError, KeyError) as exc:
                qc.loc[qc.mouse == row.mouse, ['eligible', 'reason']] = [False, str(exc)]
                print(f'  Excluded: {exc}', flush=True)
    qc.to_csv(out / 'recording_qc.csv', index=False)
    if not all_scores:
        raise ValueError('No eligible recordings; inspect recording_qc.csv.')
    scores, eqc = pd.concat(all_scores, ignore_index=True), pd.concat(all_qc, ignore_index=True)
    mice, summary, comparisons, rankings, epochs = summarize(scores, eqc, s)
    if summary.empty:
        raise ValueError('No complete mouse cohort; inspect epoch_qc.csv and per_mouse.csv.')
    tables = dict(per_mouse=mice, summary=summary, paired_comparisons=comparisons,
                  rankings=rankings, epoch_scores=epochs, epoch_qc=eqc,
                  subset_selections=pd.DataFrame(all_selections), unit_qc=pd.DataFrame(all_units))
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
    provenance = dict(settings=asdict(s), python=platform.python_version(),
                      versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                      data=str(Path(data).resolve()),
                      independent_unit='mouse; one supplied recording per mouse',
                      estimator='multivariate Gaussian-copula log determinant minus mean circular-shift MI')
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    answer = answer_text(summary, comparisons, rankings)
    (out / 'answer.txt').write_text(answer, encoding='utf-8')
    display(Markdown(answer))
    display(summary)
    display(comparisons)
    display(qc[['mouse', 'duration_s', 'out_of_clock_spikes', 'duplicate_lfp', 'eligible', 'reason']])
    plot_results(mice, summary, out)
    return tables, qc, answer
