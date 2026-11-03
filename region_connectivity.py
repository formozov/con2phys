"""Undirected connectivity for the dataset used in Q2/Q4. Import in a notebook.

Spike timestamps must be seconds on the same clock as the 500-Hz LFPs.
Outputs are descriptive coupling estimates, not significance tests.
"""
from pathlib import Path
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
from scipy.signal import coherence

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 80)}


def _tiles(s, duration, dt):
    left, right = np.maximum(s - dt, 0), np.minimum(s + dt, duration)
    previous = np.r_[0., np.maximum.accumulate(right)[:-1]]
    return np.clip(np.maximum(0, right - np.maximum(left, previous)).sum()
                   / duration, 0, 1)


def _coincidence(a, b, dt):
    idx = np.searchsorted(b, a)
    distance = np.minimum(np.abs(a - b[np.clip(idx, 0, len(b)-1)]),
                          np.abs(a - b[np.clip(idx-1, 0, len(b)-1)]))
    return np.mean(distance <= dt)


def _sttc(a, b, ta, tb, dt):
    def term(p, t):
        return 1. if p == 1. and t == 1. else (p-t)/(1-p*t)
    return .5 * (term(_coincidence(a, b, dt), tb)
                 + term(_coincidence(b, a, dt), ta))


def calculate_connectivity(dataset_folder, recordings=None, fs=500.,
                           spike_time_scale=1., spike_time_offsets=None,
                           segment_seconds=4., sttc_dt=.010, bands=None,
                           line_frequency=50., line_half_width=1.,
                           output_folder=None):
    """Calculate connectivity within each recording, then summarize recordings.

    Inputs
    ------
    dataset_folder : folder with recording/recording/*.npy or recording/*.npy.
    recordings : recording IDs, e.g. [1, 2]; None discovers numeric folders.
    fs : LFP sampling rate, Hz (500 in Q2).
    spike_time_scale : seconds per raw timestamp unit; 1 for seconds,
        .001 for milliseconds, 1/30000 for 30-kHz sample indices.
    spike_time_offsets : optional {recording_id: offset_seconds}; ADDED after
        scaling, only when justified by acquisition metadata. Defaults to 0.
    segment_seconds : Welch segment duration; 50% overlap, Hann window.
    sttc_dt : +/- coincidence window, seconds; default 10 ms.
    bands : {name: (low_Hz, high_Hz)}. Means exclude line-frequency bins.
    output_folder : optional destination for CSV tables.

    LFP-LFP uses the median channel trace from each region, matching Q2.
    Spike-spike uses every active cross-region neuron pair, not pooled STTC.
    Spike-LFP uses pooled spike COUNTS at fs (no smoothing or binarization).
    Its symmetric value averages spikes_A/LFP_B and spikes_B/LFP_A, which
    are separately retained. These are signal combinations, not directions.
    Silent units (no spikes in spikes.npy) are excluded from STTC explicitly.
    No correction for rate/unit-count differences or finite-sample bias is
    applied to coherence. Do not compare its absolute size to STTC.
    """
    root = Path(dataset_folder)
    bands = BANDS.copy() if bands is None else dict(bands)
    offsets = {str(k): float(v) for k, v in (spike_time_offsets or {}).items()}
    if not (np.isfinite(fs) and fs > 0 and np.isfinite(sttc_dt) and sttc_dt > 0
            and np.isfinite(spike_time_scale) and spike_time_scale > 0
            and np.isfinite(segment_seconds) and segment_seconds > 0):
        raise ValueError("Sampling rate, time scale, window and STTC dt must be positive.")
    for name, (lo, hi) in bands.items():
        if not 0 < lo < hi < fs / 2:
            raise ValueError(f"Invalid band {name}: {(lo, hi)}")
    recs = (sorted([p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()],
                   key=int) if recordings is None else [str(r) for r in recordings])
    if not recs:
        raise ValueError("No recordings found.")
    band_rows, spectrum_rows, unit_rows, qc_rows = [], [], [], []
    nperseg = int(round(fs * segment_seconds))
    if nperseg < 4:
        raise ValueError("Welch window needs at least four samples.")

    for rec in recs:
        print(f"Recording {rec}", flush=True)
        try:
            folder = root / rec
            if not (folder / "lfp_1.npy").exists():
                folder = folder / rec
            lfp = {}
            for area in (1, 2, 3):
                raw = np.load(folder / f"lfp_{area}.npy", mmap_mode="r")
                if raw.ndim not in (1, 2):
                    raise ValueError(f"Region {area}: expected samples or channels x samples.")
                trace = np.asarray(raw if raw.ndim == 1 else np.median(raw, axis=0),
                                   dtype=float)
                if not np.isfinite(trace).all() or np.std(trace) == 0:
                    raise ValueError(f"Region {area}: invalid or constant LFP.")
                lfp[area] = trace
            lengths = [len(x) for x in lfp.values()]
            if len(set(lengths)) != 1:
                raise ValueError(f"LFP lengths differ: {lengths}; align explicitly first.")
            n = lengths[0]
            if n < 4 * nperseg:
                raise ValueError("Recording shorter than four Welch windows.")
            duration = n / fs
            times = np.asarray(np.load(folder / "spikes.npy"), dtype=float).ravel()
            times = times * spike_time_scale + offsets.get(rec, 0.)
            clusters = np.load(folder / "clusters.npy").ravel()
            # Only load this pickled dictionary from your trusted dataset.
            meta = np.load(folder / "brain_area.npy", allow_pickle=True).item()
            ids = np.asarray(meta["cluster_id"]).ravel()
            areas = np.asarray(meta["brain_area"]).ravel().astype(int)
            if len(ids) != len(areas) or len(np.unique(ids)) != len(ids):
                raise ValueError("Invalid cluster-to-region mapping.")
            if len(times) != len(clusters) or not len(times) or not np.isfinite(times).all():
                raise ValueError("Invalid spike times or cluster array.")
            if not np.isin(clusters, ids).all():
                raise ValueError("Some clusters have no region assignment.")
            # Fail rather than silently rescale, shift, or truncate spike times.
            if times.min() < 0 or times.max() >= duration:
                raise ValueError(f"Spikes span {times.min():.3f}--{times.max():.3f} s; "
                                 f"LFP spans 0--{duration:.3f} s. Check units/alignment.")
            trains, populations, tiles = {}, {}, {}
            for area in (1, 2, 3):
                trains[area] = {cid: np.sort(times[clusters == cid])
                                for cid in ids[areas == area]}
                trains[area] = {cid: s for cid, s in trains[area].items() if len(s)}
                if not trains[area]:
                    raise ValueError(f"No active units in region {area}.")
                tiles[area] = {cid: _tiles(s, duration, sttc_dt)
                               for cid, s in trains[area].items()}
                pooled = np.concatenate(list(trains[area].values()))
                populations[area] = np.bincount(np.floor(pooled * fs).astype(int),
                                               minlength=n).astype(float)
            # Stage each recording so failures never leave partial results.
            local_bands, local_spectra, local_units = [], [], []

            def spectrum(x, y):
                if np.std(x) == 0 or np.std(y) == 0:
                    raise ValueError("Constant input to coherence.")
                f, c = coherence(x, y, fs=fs, window="hann", nperseg=nperseg,
                                 noverlap=nperseg//2, detrend="constant")
                return f, c

            def store_spectrum(a, b, metric, f, values):
                for freq, value in zip(f, values):
                    if 0 < freq <= max(hi for lo, hi in bands.values()):
                        local_spectra.append(dict(num_rec=rec, area_a=a, area_b=b,
                                                  metric=metric, frequency_Hz=freq,
                                                  value=value))
                usable = np.ones(len(f), dtype=bool)
                if line_frequency is not None:
                    for harmonic in np.arange(line_frequency, fs/2, line_frequency):
                        usable &= np.abs(f - harmonic) > line_half_width
                for band, (lo, hi) in bands.items():
                    mask = (f >= lo) & (f < hi) & usable
                    if not mask.any() or not np.isfinite(values[mask]).all():
                        raise ValueError(f"No valid coherence estimate in band {band}.")
                    local_bands.append(dict(num_rec=rec, area_a=a, area_b=b,
                                            metric=metric, band=band,
                                            value=float(np.mean(values[mask]))))

            for a, b in combinations((1, 2, 3), 2):
                f, c = spectrum(lfp[a], lfp[b])
                store_spectrum(a, b, "LFP-LFP coherence", f, c)
                f, ab = spectrum(populations[a], lfp[b])
                _, ba = spectrum(populations[b], lfp[a])
                store_spectrum(a, b, "spikes_A-LFP_B coherence", f, ab)
                store_spectrum(a, b, "spikes_B-LFP_A coherence", f, ba)
                store_spectrum(a, b, "spike-LFP symmetric coherence", f, (ab+ba)/2)
                values = []
                for ca, sa in trains[a].items():
                    for cb, sb in trains[b].items():
                        value = _sttc(sa, sb, tiles[a][ca], tiles[b][cb], sttc_dt)
                        values.append(value)
                        local_units.append(dict(num_rec=rec, area_a=a, area_b=b,
                                                cluster_a=ca, cluster_b=cb, STTC=value))
                local_bands.append(dict(num_rec=rec, area_a=a, area_b=b,
                                        metric="spike-spike STTC", band="time domain",
                                        value=float(np.mean(values))))
            band_rows.extend(local_bands)
            spectrum_rows.extend(local_spectra)
            unit_rows.extend(local_units)
            qc_rows.append(dict(num_rec=rec, status="ok", duration_s=duration,
                                reason="", **{f"active_units_{a}": len(trains[a])
                                              for a in (1, 2, 3)}))
        except (ValueError, OSError, KeyError) as exc:
            warnings.warn(f"Recording {rec} excluded: {exc}", stacklevel=2)
            qc_rows.append(dict(num_rec=rec, status="excluded", reason=str(exc)))

    per_recording = pd.DataFrame(band_rows)
    summary = pd.DataFrame()
    if not per_recording.empty:
        summary = (per_recording.groupby(["metric", "band", "area_a", "area_b"])
                   ["value"].agg(mean="mean", sd="std", n_recordings="count")
                   .reset_index())
        summary["sem"] = summary["sd"] / np.sqrt(summary["n_recordings"])
    results = dict(per_recording=per_recording, summary=summary,
                   spectra=pd.DataFrame(spectrum_rows),
                   unit_pairs=pd.DataFrame(unit_rows), qc=pd.DataFrame(qc_rows))
    if output_folder is not None:
        out = Path(output_folder)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in results.items():
            table.to_csv(out / f"{name}.csv", index=False)
    return results


def plot_connectivity(results, band="theta"):
    """Three symmetric 3x3 matrices, giving each valid recording equal weight."""
    import matplotlib.pyplot as plt
    metrics = [("LFP-LFP coherence", band, 0, 1),
               ("spike-spike STTC", "time domain", -1, 1),
               ("spike-LFP symmetric coherence", band, 0, 1)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    summary = results["summary"]
    if summary.empty:
        raise ValueError("No valid recordings; inspect results['qc'].")
    for ax, (metric, selected_band, lo, hi) in zip(axes, metrics):
        matrix = np.full((3, 3), np.nan)
        subset = summary[(summary.metric == metric) & (summary.band == selected_band)]
        for row in subset.itertuples():
            i, j = int(row.area_a)-1, int(row.area_b)-1
            matrix[i, j] = matrix[j, i] = row.mean
        im = ax.imshow(np.ma.masked_invalid(matrix), vmin=lo, vmax=hi,
                       cmap="coolwarm" if lo < 0 else "viridis")
        for i, j in combinations(range(3), 2):
            if np.isfinite(matrix[i, j]):
                for r, c in ((i, j), (j, i)):
                    ax.text(c, r, f"{matrix[r, c]:.3f}", ha="center", va="center",
                            bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
        ax.set(xticks=range(3), yticks=range(3), xticklabels=[1, 2, 3],
               yticklabels=[1, 2, 3], xlabel="Region", ylabel="Region",
               title=f"{metric}\n{selected_band}")
        fig.colorbar(im, ax=ax, shrink=.8)
    return fig
