"""Q14: full-recording STTC functional networks and within-area modularity.

The same source is embedded as executable cells in Q14.ipynb by its builder.
Raw recordings are read only. Times are seconds throughout.
"""
# %% Setup
from pathlib import Path
from itertools import combinations
from dataclasses import dataclass, asdict
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import networkx as nx
import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = ROOT / 'q14_results'
AREAS = (1, 2, 3)


@dataclass(frozen=True)
class Settings:
    dt_ms: tuple = (5, 10, 20, 50, 100)
    fs: float = 500.0
    resolution: float = 1.0
    louvain_starts: int = 10
    subset_repeats: int = 20
    density: float = 0.20
    bootstrap_repeats: int = 10000
    seed: int = 14
    intertrial: bool = True
    # Optional verified (mouse, start_seconds, stop_seconds) tuples.
    bounds_overrides: tuple = ()


def validate_settings(settings):
    if (not settings.dt_ms or len(set(settings.dt_ms)) != len(settings.dt_ms)
            or not np.isfinite(settings.dt_ms).all() or min(settings.dt_ms) <= 0):
        raise ValueError('Choose distinct positive finite STTC half-windows in ms.')
    if not np.isfinite([settings.fs, settings.resolution, settings.density]).all():
        raise ValueError('Nonfinite settings.')
    if settings.fs <= 0 or settings.resolution <= 0 or not 0 < settings.density <= 1:
        raise ValueError('Invalid sampling rate, resolution or density.')
    for value in (settings.louvain_starts, settings.subset_repeats, settings.bootstrap_repeats):
        if not isinstance(value, int) or value < 1:
            raise ValueError('Repeat counts must be positive integers.')
    seen = set()
    for mouse, start, stop in settings.bounds_overrides:
        if mouse in seen or not np.isfinite([start, stop]).all() or stop <= start:
            raise ValueError('Bounds overrides must be unique and finite increasing intervals.')
        seen.add(mouse)


# %% Recording bounds and trial intervals
def discover_recordings(data):
    folders = sorted({p.parent for pattern in ('*/spikes.npy', '*/*/spikes.npy')
                      for p in Path(data).glob(pattern) if p.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    if not folders or len({p.name for p in folders}) != len(folders):
        raise ValueError('Need unique numeric recording folders containing spikes.npy.')
    return folders


def recording_bounds(folder, fs):
    """Actual acquisition extent; the 500-Hz LFP clock is shared with spikes."""
    lengths = []
    for area in AREAS:
        raw = np.load(folder / f'lfp_{area}.npy', mmap_mode='r')
        if raw.ndim not in (1, 2):
            raise ValueError(f'Unexpected LFP shape in {folder}: {raw.shape}')
        lengths.append(raw.shape[-1])
    if len(set(lengths)) != 1 or lengths[0] <= 0:
        raise ValueError(f'LFP recording lengths disagree in {folder}.')
    return 0.0, lengths[0] / fs


def merge_intervals(intervals):
    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    if not len(intervals):
        return intervals
    merged = []
    for left, right in intervals[np.argsort(intervals[:, 0], kind='stable')]:
        if not np.isfinite([left, right]).all() or right <= left:
            raise ValueError('Intervals must have finite increasing boundaries.')
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(right, merged[-1][1])
        else:
            merged.append([left, right])
    return np.asarray(merged)


def intertrial_intervals(trials, start, stop):
    """Complement of union([trial_start, trial_end)); no duration/label filter.

    Trials intersecting acquisition boundaries are clipped before unioning.
    A malformed trial makes the optional intertrial analysis unavailable;
    it never silently becomes an intertrial interval. Full recording is valid.
    """
    boundaries = trials[['trial_start', 'trial_end']].to_numpy(float)
    if not np.isfinite(boundaries).all() or np.any(boundaries[:, 1] <= boundaries[:, 0]):
        raise ValueError('Invalid trial boundaries: cannot define intertrial periods.')
    clipped = np.column_stack((np.maximum(start, boundaries[:, 0]),
                               np.minimum(stop, boundaries[:, 1])))
    excluded = merge_intervals(clipped[clipped[:, 1] > clipped[:, 0]])
    kept, previous = [], start
    for left, right in excluded:
        if left > previous:
            kept.append([previous, left])
        previous = right
    if previous < stop:
        kept.append([previous, stop])
    return np.asarray(kept, dtype=float).reshape(-1, 2), excluded


def resolve_bounds(lfp_start, lfp_stop, spike_min, spike_max, override=None):
    if override is not None:
        start, stop = override
        if not np.isfinite([start, stop]).all() or stop <= start or spike_min < start or spike_max >= stop:
            raise ValueError('Verified recording bounds must contain every spike.')
        return float(start), float(stop), 'verified_override'
    if spike_min >= lfp_start and spike_max < lfp_stop:
        return lfp_start, lfp_stop, 'lfp_consistent'
    # Do not discard spikes or silently rescale/shift their timestamps.
    # These are estimated observation bounds, not verified acquisition metadata.
    return min(lfp_start, spike_min), max(lfp_stop, np.nextafter(spike_max, np.inf)), 'estimated_spike_extension'


def load_recording(folder, fs, override=None):
    lfp_start, lfp_stop = recording_bounds(folder, fs)
    times = np.load(folder / 'spikes.npy').ravel()
    clusters = np.load(folder / 'clusters.npy').ravel()
    # Pickled dictionary is from the user's trusted local dataset.
    meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
    ids, areas = np.asarray(meta['cluster_id']).ravel(), np.asarray(meta['brain_area']).ravel()
    if (len(times) != len(clusters) or not len(times) or not np.isfinite(times).all()
            or len(ids) != len(areas) or len(np.unique(ids)) != len(ids)
            or not np.isin(clusters, ids).all() or not np.isin(areas, AREAS).all()):
        raise ValueError(f'Invalid spike metadata or acquisition alignment in {folder}.')
    start, stop, bounds_source = resolve_bounds(lfp_start, lfp_stop, times.min(), times.max(), override)
    bounds = dict(start_s=start, stop_s=stop, bounds_source=bounds_source,
                  lfp_start_s=lfp_start, lfp_stop_s=lfp_stop,
                  spike_min_s=float(times.min()), spike_max_s=float(times.max()),
                  n_spikes_outside_lfp=int(np.count_nonzero((times < lfp_start) | (times >= lfp_stop))))
    order = np.argsort(clusters, kind='stable')
    clusters, times = clusters[order], times[order]
    trains = [np.sort(times[np.searchsorted(clusters, unit, side='left'):
                            np.searchsorted(clusters, unit, side='right')]) for unit in ids]
    return ids, areas, trains, bounds


# %% STTC at multiple timescales, including disjoint kept intervals
def prepare_train(times, intervals):
    """Keep spikes on half-open intervals, retaining the source interval ID."""
    times = np.asarray(times, dtype=float)
    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    if (not np.isfinite(times).all() or np.any(np.diff(times) < 0)
            or not np.isfinite(intervals).all()
            or np.any(intervals[:, 1] <= intervals[:, 0])
            or np.any(intervals[1:, 0] < intervals[:-1, 1])):
        raise ValueError('Need sorted spikes and ordered nonoverlapping intervals.')
    if not len(intervals):
        return np.array([], dtype=float), np.array([], dtype=int)
    labels = np.searchsorted(intervals[:, 0], times, side='right') - 1
    valid = (labels >= 0) & (times < intervals[np.maximum(labels, 0), 1])
    return times[valid], labels[valid]


def tiled_fractions(prepared, intervals, dts):
    """Union coverage clipped independently to each kept interval."""
    times, labels = prepared
    duration = np.diff(intervals, axis=1).sum()
    if duration <= 0:
        return np.full(len(dts), np.nan)
    if not len(times):
        return np.zeros(len(dts))
    starts, stops = intervals[labels].T
    first = np.r_[True, labels[1:] != labels[:-1]]
    values = []
    for dt in dts:
        left, right = np.maximum(times - dt, starts), np.minimum(times + dt, stops)
        # right is monotonic because the spikes and disjoint intervals are sorted.
        previous = np.r_[0.0, right[:-1]]
        previous[first] = starts[first]
        covered = np.maximum(0.0, right - np.maximum(left, previous)).sum()
        values.append(np.clip(covered / duration, 0.0, 1.0))
    return np.asarray(values)


def nearest_distances(a, b):
    """Nearest spike only within the same kept interval; never across a gap."""
    times_a, labels_a = a
    times_b, labels_b = b
    distance = np.full(len(times_a), np.inf)
    if not len(times_b):
        return distance
    insertion = np.searchsorted(times_b, times_a)
    for candidate in (insertion - 1, insertion):
        valid = (candidate >= 0) & (candidate < len(times_b))
        safe = np.clip(candidate, 0, len(times_b) - 1)
        valid &= labels_a == labels_b[safe]
        distance = np.minimum(distance, np.where(valid, np.abs(times_a - times_b[safe]), np.inf))
    return distance


def sttc_term(p, tiled):
    denominator = 1.0 - p * tiled
    result = np.ones_like(denominator, dtype=float)
    np.divide(p - tiled, denominator, out=result, where=denominator != 0)
    return result


def sttc_matrices(trains, intervals, dts):
    """STTC [timescale, neuron, neuron], plus kept-spike counts.

    For disjoint intervals, accumulate coincidence NUMERATORS and union coverage
    before normalization. This is neither concatenation nor a mean of STTCs.
    Empty trains have undefined (NaN) STTC, including their diagonal.
    """
    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    dts = np.asarray(dts, dtype=float)
    if dts.ndim != 1 or not len(dts) or not np.isfinite(dts).all() or np.any(dts <= 0):
        raise ValueError('STTC half-windows must be positive finite seconds.')
    prepared = [prepare_train(train, intervals) for train in trains]
    counts = np.array([len(p[0]) for p in prepared])
    matrices = np.full((len(dts), len(trains), len(trains)), np.nan)
    tiles = [tiled_fractions(p, intervals, dts) for p in prepared]
    for i in range(len(trains)):
        if counts[i] == 0:
            continue
        matrices[:, i, i] = 1.0
        for j in range(i + 1, len(trains)):
            if counts[j] == 0:
                continue
            pa = (nearest_distances(prepared[i], prepared[j])[:, None] <= dts).mean(axis=0)
            pb = (nearest_distances(prepared[j], prepared[i])[:, None] <= dts).mean(axis=0)
            value = .5 * (sttc_term(pa, tiles[j]) + sttc_term(pb, tiles[i]))
            matrices[:, i, j] = matrices[:, j, i] = value
    return matrices, counts


# %% Graph construction and repeated modularity optimization
def positive_adjacency(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T)):
        raise ValueError('Graph requires a finite symmetric STTC matrix.')
    adjacency = np.maximum(matrix, 0.0)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def fixed_density_adjacency(adjacency, density, rng):
    """Strongest positive edges; never turn negative STTC into an edge.

    Use a common feasible density across areas: availability is checked before
    calling this function. Random tie-breaking is seeded and documented.
    """
    n = len(adjacency)
    i, j = np.triu_indices(n, 1)
    count = max(1, int(np.floor(density * len(i)))) if len(i) else 0
    positive = np.flatnonzero(adjacency[i, j] > 0)
    if len(positive) < count:
        raise ValueError('Insufficient positive edges for requested density.')
    permuted = rng.permutation(positive)
    rank = permuted[np.argsort(-adjacency[i[permuted], j[permuted]], kind='stable')]
    selected = rank[:count]
    result = np.zeros_like(adjacency)
    result[i[selected], j[selected]] = adjacency[i[selected], j[selected]]
    return result + result.T


def optimize_modularity(adjacency, settings):
    graph = nx.from_numpy_array(adjacency)
    pairs = len(adjacency) * (len(adjacency) - 1) // 2
    common = dict(n_neurons=len(adjacency), n_edges=graph.number_of_edges(),
                  edge_density=graph.number_of_edges() / pairs if pairs else np.nan,
                  total_weight=float(adjacency.sum() / 2))
    if len(adjacency) < 3 or graph.size(weight='weight') <= 0:
        return dict(**common, q=np.nan, q_seed_sd=np.nan, n_communities=np.nan,
                    best_seed=np.nan, status='too_few_neurons' if len(adjacency) < 3 else 'no_positive_edges')
    scored = []
    for seed in range(settings.seed, settings.seed + settings.louvain_starts):
        communities = nx.community.louvain_communities(
            graph, weight='weight', resolution=settings.resolution, seed=seed)
        q = nx.community.modularity(graph, communities, weight='weight', resolution=settings.resolution)
        scored.append((q, len(communities), seed))
    q, n_communities, seed = max(scored, key=lambda item: item[0])
    return dict(**common, q=q, q_seed_sd=float(np.std([x[0] for x in scored])),
                n_communities=n_communities, best_seed=seed, status='ok')


def score_networks(matrices, ids, settings, mouse, condition):
    """All active neurons plus size/density controls; repeats stay within mouse."""
    n_match = min(len(ids[a]) for a in AREAS)
    rows, subsets = [], []
    rng = np.random.default_rng(np.random.SeedSequence([settings.seed, int(mouse)]))
    selected = {a: [np.sort(rng.choice(len(ids[a]), n_match, replace=False))
                     for _ in range(settings.subset_repeats)] for a in AREAS}
    for area in AREAS:
        for repeat, index in enumerate(selected[area]):
            subsets.append(dict(mouse=mouse, condition=condition, area=area, repeat=repeat,
                                n_neurons=n_match, cluster_ids=json.dumps(ids[area][index].tolist())))
    for k, dt in enumerate(settings.dt_ms):
        adjacency = {a: positive_adjacency(matrices[a][k]) for a in AREAS}
        feasible = all((len(ids[a]) * (len(ids[a]) - 1) // 2 > 0 and
                       np.count_nonzero(np.triu(adjacency[a], 1)) >=
                       max(1, int(np.floor(settings.density * len(ids[a]) * (len(ids[a]) - 1) / 2))))
                       for a in AREAS)
        for area in AREAS:
            optimized = {}
            for variant in ('all_positive', 'matched_neurons', 'fixed_density'):
                repeats = settings.subset_repeats if variant == 'matched_neurons' else 1
                for repeat in range(repeats):
                    base = dict(mouse=mouse, condition=condition, dt_ms=dt,
                                area=area, variant=variant, repeat=repeat)
                    if variant == 'fixed_density' and not feasible:
                        rows.append(dict(**base, q=np.nan, status='density_unavailable_in_one_or_more_areas'))
                        continue
                    graph = adjacency[area]
                    graph_key = tuple(range(len(graph)))
                    if variant == 'matched_neurons':
                        index = selected[area][repeat]
                        graph = graph[np.ix_(index, index)]
                        graph_key = tuple(index.tolist())
                    elif variant == 'fixed_density':
                        tie_rng = np.random.default_rng(np.random.SeedSequence(
                            [settings.seed, int(mouse), area, int(dt)]))
                        graph = fixed_density_adjacency(graph, settings.density, tie_rng)
                        graph_key = 'fixed_density'
                    if graph_key not in optimized:
                        optimized[graph_key] = optimize_modularity(graph, settings)
                    rows.append(dict(**base, **optimized[graph_key]))
    return rows, subsets


# %% Paired mouse-level inference
def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(pvalues), np.nan)
    finite = np.flatnonzero(np.isfinite(pvalues))
    order = finite[np.argsort(pvalues[finite])]
    if len(order):
        adjusted[order] = np.minimum(1.0, np.maximum.accumulate(
            pvalues[order] * np.arange(len(order), 0, -1)))
    return adjusted


def signflip_p(differences):
    differences = np.asarray(differences, dtype=float)
    if not 1 <= len(differences) <= 22 or not np.isfinite(differences).all():
        raise ValueError('Exact sign flips require 1-22 finite independent mouse differences.')
    observed = abs(differences.mean())
    extreme = 0
    for start in range(0, 2 ** len(differences), 4096):
        bits = np.arange(start, min(start + 4096, 2 ** len(differences)), dtype=np.uint64)
        signs = 2 * ((bits[:, None] >> np.arange(len(differences), dtype=np.uint64)) & 1).astype(float) - 1
        extreme += np.count_nonzero(np.abs(signs @ differences / len(differences)) >= observed - 1e-12)
    return extreme / 2 ** len(differences)


def summarize_scores(scores, settings):
    keys = ['condition', 'variant', 'dt_ms']
    per_mouse = scores.groupby(keys + ['mouse', 'area'], as_index=False).agg(
        q=('q', 'mean'), q_subset_sd=('q', 'std'), valid_repeats=('q', 'count'),
        total_repeats=('q', 'size'), n_neurons=('n_neurons', 'mean'),
        n_edges=('n_edges', 'mean'), edge_density=('edge_density', 'mean'),
        q_seed_sd=('q_seed_sd', 'mean'), n_communities=('n_communities', 'mean'))
    # Do not silently average only the subsets with defined modularity.
    per_mouse.loc[per_mouse.valid_repeats != per_mouse.total_repeats, 'q'] = np.nan
    summaries, comparisons, rankings = [], [], []
    for key, group in per_mouse.groupby(keys):
        base = dict(zip(keys, key))
        wide = group.pivot(index='mouse', columns='area', values='q').reindex(columns=AREAS).dropna()
        if len(wide) < 2:
            continue
        values = wide.to_numpy()
        rng = np.random.default_rng(settings.seed)
        boot = values[rng.integers(len(values), size=(settings.bootstrap_repeats, len(values)))].mean(axis=1)
        for i, area in enumerate(AREAS):
            summaries.append(dict(**base, area=area, n_mice=len(values), mean_q=values[:, i].mean(),
                                  ci_low=np.quantile(boot[:, i], .025), ci_high=np.quantile(boot[:, i], .975),
                                  mouse_ids=json.dumps(wide.index.tolist())))
        means = values.mean(axis=0)
        order = np.argsort(means)
        rankings.append(dict(**base, n_mice=len(values), lowest_mean_area=AREAS[order[0]],
                             tied_lowest=bool(np.isclose(means[order[0]], means[order[1]], atol=1e-12, rtol=0)),
                             mean_order=' < '.join(str(AREAS[i]) for i in order)))
        for i, j in combinations(range(3), 2):
            differences = values[:, i] - values[:, j]
            boot_difference = boot[:, i] - boot[:, j]
            comparisons.append(dict(**base, area_a=AREAS[i], area_b=AREAS[j], n_mice=len(values),
                                    difference=differences.mean(), ci_low=np.quantile(boot_difference, .025),
                                    ci_high=np.quantile(boot_difference, .975), p=signflip_p(differences),
                                    n_a_lower=int(np.count_nonzero(differences < 0))))
    summary, paired = pd.DataFrame(summaries), pd.DataFrame(comparisons)
    if not paired.empty:
        # Fifteen contrasts across ALL FIVE dt values form one family per condition/variant.
        paired['p_holm'] = paired.groupby(['condition', 'variant'])['p'].transform(
            lambda series: holm_adjust(series.to_numpy()))
    return per_mouse, summary, paired, pd.DataFrame(rankings)


# %% End-to-end analysis and provenance
def input_manifest(folders):
    rows = []
    for folder in folders:
        for name in ('spikes.npy', 'clusters.npy', 'brain_area.npy', 'lfp_1.npy', 'lfp_2.npy', 'lfp_3.npy', 'trial_data.csv'):
            path = folder / name
            if not path.exists():
                rows.append(dict(mouse=int(folder.name), path=str(path.resolve()), missing=True))
                continue
            stat = path.stat()
            rows.append(dict(mouse=int(folder.name), path=str(path.resolve()), missing=False,
                             bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return rows


def run_analysis(data=DATA, out=OUT, settings=Settings(), recordings=None, recompute=False):
    validate_settings(settings)
    data, out = Path(data), Path(out)
    folders = discover_recordings(data)
    if recordings is not None:
        wanted = {str(r) for r in recordings}
        folders = [p for p in folders if p.name in wanted]
        if {p.name for p in folders} != wanted:
            raise ValueError('Some requested recordings were not found.')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(asdict(settings)))
    # Builder regenerates the notebook from exactly this scientific source.
    source = ROOT / 'q14_analysis.py'
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    pandas=pd.__version__, scipy=scipy.__version__, networkx=nx.__version__)
    signature = dict(settings=config, inputs=input_manifest(folders), versions=versions,
                     implementation_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    products = ('repeat_scores.csv', 'per_mouse.csv', 'area_summary.csv', 'paired_comparisons.csv',
                'rankings.csv', 'recording_qc.csv', 'unit_qc.csv', 'intervals.csv', 'subset_units.csv')
    metadata_path = out / 'configuration.json'
    if not recompute and metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding='utf-8'))
        if previous.get('cache_key') == cache_key and all((out / name).exists() for name in products):
            print(f'Using matching cached Q14 results: {out}', flush=True)
            return {name[:-4]: pd.read_csv(out / name) for name in products}
    started = time.time()
    rows, subsets, qc, units, intervals_rows = [], [], [], [], []
    matrices_out = out / 'sttc_matrices'
    matrices_out.mkdir(exist_ok=True)
    for folder in folders:
        mouse = int(folder.name)
        print(f'Recording {mouse}: loading full acquisition', flush=True)
        overrides = {int(m): (left, right) for m, left, right in settings.bounds_overrides}
        ids, areas, trains, bounds = load_recording(folder, settings.fs, overrides.get(mouse))
        start, stop = bounds['start_s'], bounds['stop_s']
        if bounds['bounds_source'] == 'estimated_spike_extension':
            print(f'  Estimated bounds [{start:.6f}, {stop:.6f}): '
                  f'{bounds["n_spikes_outside_lfp"]} spikes outside LFP extent; '
                  'also report sensitivity excluding this recording.', flush=True)
        conditions = {'full_recording': np.array([[start, stop]])}
        intertrial_status = 'not_requested'
        n_trials = 0
        if settings.intertrial:
            try:
                trials = pd.read_csv(folder / 'trial_data.csv')
                n_trials = len(trials)
                kept, excluded = intertrial_intervals(trials, start, stop)
                if not len(kept):
                    raise ValueError('No intertrial observation time remains.')
                conditions['intertrial_only'] = kept
                intertrial_status = 'ok'
            except (ValueError, KeyError, OSError) as error:
                intertrial_status = str(error)
                print(f'  Intertrial sensitivity unavailable: {error}', flush=True)
        for condition, intervals in conditions.items():
            duration = float(np.diff(intervals, axis=1).sum())
            for index, (left, right) in enumerate(intervals):
                intervals_rows.append(dict(mouse=mouse, condition=condition, interval=index,
                                           start_s=left, stop_s=right))
            counts = np.zeros(len(ids), dtype=int)
            matrices, active_ids = {}, {}
            for area in AREAS:
                area_index = np.flatnonzero(areas == area)
                area_matrices, area_counts = sttc_matrices(
                    [trains[i] for i in area_index], intervals, np.asarray(settings.dt_ms) / 1000)
                counts[area_index] = area_counts
                available = (areas == area) & (counts > 0)
                index = np.flatnonzero(available)
                active = np.flatnonzero(area_counts > 0)
                active_ids[area] = ids[index]
                matrices[area] = area_matrices[:, active][:, :, active]
                np.savez_compressed(matrices_out / f'mouse_{mouse}_area_{area}_{condition}.npz',
                                    sttc=matrices[area], cluster_ids=ids[index], dt_ms=settings.dt_ms,
                                    intervals=intervals)
            for unit, area, train, nspikes in zip(ids, areas, trains, counts):
                coverage = tiled_fractions(prepare_train(train, intervals), intervals,
                                           np.asarray(settings.dt_ms) / 1000)
                units.append(dict(mouse=mouse, condition=condition, area=int(area), cluster_id=int(unit),
                                  n_spikes=int(nspikes), rate_hz=nspikes / duration, included=bool(nspikes > 0),
                                  **{f'tiled_fraction_{dt}ms': value for dt, value in zip(settings.dt_ms, coverage)}))
            print(f'  {condition}: {duration:.1f} s; active neurons '
                  f'{[len(active_ids[a]) for a in AREAS]}; optimizing modularity', flush=True)
            local_rows, local_subsets = score_networks(matrices, active_ids, settings, mouse, condition)
            rows.extend(local_rows)
            subsets.extend(local_subsets)
            qc.append(dict(mouse=mouse, condition=condition, **bounds,
                           acquisition_s=stop - start, analyzed_s=duration, n_intervals=len(intervals),
                           n_trials=n_trials, intertrial_status=intertrial_status,
                           matched_n=min(len(active_ids[a]) for a in AREAS)))
        # Recovery artifact is explicitly partial, never treated as a complete cache.
        pd.DataFrame(rows).to_csv(out / 'repeat_scores_partial.csv', index=False)
    scores = pd.DataFrame(rows)
    per_mouse, summary, paired, rankings = summarize_scores(scores, settings)
    verified_mice = {row['mouse'] for row in qc if row['bounds_source'] != 'estimated_spike_extension'}
    if len(verified_mice) != len(folders):
        verified_scores = scores.loc[scores.mouse.isin(verified_mice) & scores.condition.eq('full_recording')].copy()
        verified_scores['condition'] = 'full_recording_verified_bounds'
        if verified_scores.mouse.nunique() >= 2:
            v_mouse, v_summary, v_paired, v_ranks = summarize_scores(verified_scores, settings)
            per_mouse = pd.concat([per_mouse, v_mouse], ignore_index=True)
            summary = pd.concat([summary, v_summary], ignore_index=True)
            paired = pd.concat([paired, v_paired], ignore_index=True)
            rankings = pd.concat([rankings, v_ranks], ignore_index=True)
    results = dict(repeat_scores=scores, per_mouse=per_mouse, area_summary=summary,
                   paired_comparisons=paired, rankings=rankings, recording_qc=pd.DataFrame(qc),
                   unit_qc=pd.DataFrame(units), intervals=pd.DataFrame(intervals_rows),
                   subset_units=pd.DataFrame(subsets))
    for name, frame in results.items():
        frame.to_csv(out / f'{name}.csv', index=False)
    metadata = dict(**signature, cache_key=cache_key, elapsed_s=time.time() - started)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Finished Q14 in {metadata["elapsed_s"]:.1f} s. Results: {out}', flush=True)
    return results


# %% Figures and interpretation
def plot_results(results, out=OUT, settings=Settings()):
    out = Path(out)
    summary, per_mouse = results['area_summary'], results['per_mouse']
    if summary.empty:
        raise ValueError('No complete paired cohort with at least two mice.')
    colors = {1: '#246bce', 2: '#db8131', 3: '#8b60be'}
    conditions = sorted(summary.condition.unique(), key=lambda s: s != 'full_recording')
    variants = ('all_positive', 'matched_neurons', 'fixed_density')
    fig, axes = plt.subplots(len(conditions), 3, figsize=(15, 4 * len(conditions)), squeeze=False,
                             constrained_layout=True)
    labels = dict(all_positive='All active neurons; positive weights',
                  matched_neurons='Matched neuron counts within mouse',
                  fixed_density=f'Strongest positive edges; {settings.density:.0%} density')
    for row, condition in enumerate(conditions):
        for col, variant in enumerate(variants):
            ax = axes[row, col]
            for area in AREAS:
                group = summary.loc[(summary.condition == condition) & (summary.variant == variant)
                                    & (summary.area == area)].sort_values('dt_ms')
                if group.empty:
                    continue
                x, y = group.dt_ms.to_numpy(), group.mean_q.to_numpy()
                ax.plot(x, y, 'o-', color=colors[area], label=f'Area {area}')
                ax.fill_between(x, group.ci_low.to_numpy(), group.ci_high.to_numpy(), color=colors[area], alpha=.15)
            ax.set_xscale('log')
            ax.set_xticks(sorted(summary.dt_ms.unique()), labels=sorted(summary.dt_ms.unique()))
            ax.set(xlabel='STTC half-window dt (ms)', ylabel='Optimized modularity Q',
                   title=condition.replace('_', ' ') + '\n' + labels[variant])
            ax.grid(alpha=.2)
            ax.legend()
    fig.savefig(out / 'modularity_timescales.png', dpi=160)
    plt.show()
    primary = per_mouse.loc[(per_mouse.condition == 'full_recording') & (per_mouse.variant == 'all_positive')]
    dts = sorted(primary.dt_ms.unique())
    fig, axes = plt.subplots(1, len(dts), figsize=(3 * len(dts), 4), sharey=True, constrained_layout=True)
    for ax, dt in zip(np.atleast_1d(axes), dts):
        wide = primary.loc[primary.dt_ms == dt].pivot(index='mouse', columns='area', values='q').reindex(columns=AREAS).dropna()
        for _, values in wide.iterrows():
            ax.plot(AREAS, values.to_numpy(), 'o-', color='gray', alpha=.4, lw=.8, ms=3)
        ax.plot(AREAS, wide.mean().to_numpy(), 'o-', color='black', lw=2)
        ax.set(xticks=AREAS, xlabel='Brain area', title=f'dt = {dt} ms; n = {len(wide)}')
    axes[0].set_ylabel('Full-recording modularity Q')
    fig.savefig(out / 'paired_mice.png', dpi=160)
    plt.show()


def write_report(results, out=OUT, settings=Settings()):
    rankings, summary, paired = (results[k] for k in ('rankings', 'area_summary', 'paired_comparisons'))
    lines = ['# Q14: In which brain area is modularity lowest?', '',
             'Primary: the entire acquisition, including all trials and intertrial periods. '
             'One positive-weight STTC neuron network per area/mouse/half-window. '
             'No diagonal edges; negative STTC is set to zero. '
             'Louvain is repeated and its highest Q retained at fixed resolution. '
             'The graph describes positive functional associations, not anatomical connections.', '',
             '## Full-recording area ranking', '',
             '| STTC half-window (ms) | Area with lowest mean Q | Mean Q in areas 1 / 2 / 3 | Paired mice |',
             '|---|---|---|---|']
    primary_ranks = rankings.loc[(rankings.condition == 'full_recording') & (rankings.variant == 'all_positive')]
    for row in primary_ranks.itertuples():
        means = summary.loc[(summary.condition == row.condition) & (summary.variant == row.variant)
                            & (summary.dt_ms == row.dt_ms)].set_index('area').mean_q
        winner = 'tie' if row.tied_lowest else str(row.lowest_mean_area)
        lines.append(f'| {row.dt_ms} | {winner} | ' + ' / '.join(f'{means[a]:.4f}' for a in AREAS) + f' | {row.n_mice} |')
    lines += ['', 'Lowest mean is a descriptive ranking. Evidence for an area difference is assessed '
              'with paired differences, their mouse-bootstrap confidence intervals, and exact '
              'two-sided sign-flip tests. These tests assume independent mice and a symmetric '
              'difference distribution under the null. Holm correction covers all three '
              'area contrasts across all five half-windows within each condition/variant. '
              'Bootstrap intervals are pointwise, not simultaneous.', '',
              '## Sensitivity analyses', '',
              '- Matched neurons: use each mouse/condition\'s smallest active area count; average '
              'random-subset Q before inference. Counts vary between mice. '
              'Any undefined subset makes that mouse-area score undefined. '
              'Small populations can have unstable modularity.',
              f'- Fixed density: keep the strongest positive weights up to {settings.density:.0%} of possible edges '
              '(integer rounding; actual density exported). A timescale is unavailable for all '
              'three areas of a mouse if any area lacks enough positive edges. '
              'This control uses all active neurons, so it does not simultaneously match neuron counts.',
              '- Intertrial-only: complement of the union of [trial_start, trial_end), including '
              'time before the first trial and after the last. No trial duration or behavioral-label '
              'selection. Coincidences and tiled coverage never cross excluded trials. '
              'Aggregate coincidence counts and covered durations before normalization. '
              'This sensitivity uses a different behavioral-state mixture and is not automatically spontaneous activity.',
              '- Every comparison uses complete three-area mouse pairs. Cohort IDs, undefined networks, '
              'edge density, active/silent units, retained intervals, and optimizer variability are exported.', '',
              '## Interpretation limits', '',
              'Full-recording STTC includes task-locked activity and slow shared modulation. '
              'Its chance-coverage correction does not remove common inputs or establish direct coupling. '
              'STTC half-windows are not Pearson bin widths. Larger half-windows may approach coverage saturation. '
              'Q values depend on graph construction, neuron sampling, resolution and timescale. '
              'No randomized-network significance test is performed; optimized Q alone does not '
              'establish community structure beyond chance. Algorithm seeds and neuron subsets '
              'are technical repetitions, not additional mice.', '',
              'Observation bounds normally use 0 to LFP samples / fs. If spikes fall outside that '
              'extent, keep every spike by extending to the observed spike extent, explicitly '
              'flag the bounds as estimated, and repeat full-recording inference excluding '
              'those mice (full_recording_verified_bounds). Estimated endpoints cannot recover '
              'unknown silent time beyond the observed spike span. Settings.bounds_overrides '
              'accepts verified (mouse, start, stop) tuples when acquisition metadata is available. '
              'No acquisition artifacts are silently removed. Areas retain anonymous labels 1/2/3.', '',
              'Sources: [Cutts & Eglen, 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4205553/); '
              '[NetworkX Louvain](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html).', '']
    path = Path(out) / 'report.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return '\n'.join(lines)


# %% CLI
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--recordings', type=int, nargs='+')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    results = run_analysis(args.data, args.out, recordings=args.recordings, recompute=args.recompute)
    write_report(results, args.out)
    plot_results(results, args.out)
