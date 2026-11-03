"""Q10: baseline single-neuron and held-out PCA autocorrelation timescales.

Run ``python q10_analysis.py`` or use Q10.ipynb. Raw inputs are read only.
Times are seconds; exported timescales and lags are milliseconds.
"""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = Path(r"C:\Users\Admin\Documents\Barcelona_Hackathon\dataset")
OUT = ROOT / "q10_results"
SEED = 10
AREAS = (1, 2, 3)
N_BOOT = 2000
COLORS = {1: "#3575b5", 2: "#dd8132", 3: "#459960"}
CONFIGS = {
    "primary": dict(window=.5, dt=.05, fit_start=50, max_lag=400),
    "bins_25ms": dict(window=.5, dt=.025, fit_start=50, max_lag=400),
    "baseline_1s": dict(window=1., dt=.05, fit_start=50, max_lag=800),
    "fit_from_100ms": dict(window=.5, dt=.05, fit_start=100, max_lag=400),
}
METHODS = ("classical", "PCA_PC1", "PCA_top3", "PCA_counts_PC1", "PCA_matched5_PC1")


def discover(data):
    files = list(data.glob("*/spikes.npy")) + list(data.glob("*/*/spikes.npy"))
    folders = sorted({p.parent.resolve() for p in files if p.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    ids = [int(p.name) for p in folders]
    if not folders or len(ids) != len(set(ids)):
        raise ValueError("Need one unique numeric recording folder per mouse.")
    return folders


def load_recording(folder):
    times = np.asarray(np.load(folder / "spikes.npy"), dtype=float).ravel()
    clusters = np.load(folder / "clusters.npy").ravel()
    # Only this trusted local metadata dictionary requires pickle loading.
    meta = np.load(folder / "brain_area.npy", allow_pickle=True).item()
    ids = np.asarray(meta["cluster_id"]).ravel()
    areas = np.asarray(meta["brain_area"]).ravel().astype(int)
    if (not len(times) or len(times) != len(clusters) or not np.isfinite(times).all()
            or len(ids) != len(areas) or len(set(ids)) != len(ids)
            or not np.isin(clusters, ids).all() or not np.isin(areas, AREAS).all()):
        raise ValueError(f"Invalid spike/area metadata in {folder}")
    order = np.argsort(clusters, kind="stable")
    c, t = clusters[order], times[order]
    trains = []
    for cid in ids:
        lo = np.searchsorted(c, cid, side="left")
        hi = np.searchsorted(c, cid, side="right")
        trains.append(np.sort(t[lo:hi]))
    trials = pd.read_csv(folder / "trial_data.csv")
    return times, ids, areas, trains, trials


def baseline_trials(trials, spike_min, spike_max, window):
    """Exclusive rejection reasons; no invented time shifts or LFP clock use."""
    cols = ["trial_start", "stim_start", "outcome", "trial_end"]
    v = trials[cols].to_numpy(dtype=float)
    reason = np.full(len(trials), "ok", dtype=object)
    def reject(mask, label):
        reason[(reason == "ok") & mask] = label
    reject(~np.isfinite(v).all(axis=1), "nonfinite_event")
    reject(~((v[:, 0] < v[:, 1]) & (v[:, 1] <= v[:, 2]) & (v[:, 2] < v[:, 3])),
           "invalid_event_order")
    reject(trials.stim_start.duplicated(keep="first").to_numpy(), "duplicate_stimulus")
    starts, ends = v[:, 1] - window, v[:, 1]
    reject(starts < v[:, 0] - 1e-9, "short_foreperiod")
    reject((starts < spike_min) | (ends > spike_max), "outside_observed_spike_span")
    # Guard against counting the same recorded interval twice.
    last_end = -np.inf
    for i in np.argsort(starts):
        if reason[i] == "ok":
            if starts[i] < last_end - 1e-9:
                reason[i] = "overlapping_baseline"
            else:
                last_end = ends[i]
    qc = pd.DataFrame(dict(trial_row=np.arange(len(trials)), baseline_start_s=starts,
                           baseline_end_s=ends, status=reason))
    return starts[reason == "ok"], qc


def bin_trials(trains, starts, window, dt):
    """Trials x bins x units; [left,right) spike counts with exact event edges."""
    nbin = int(round(window / dt))
    edges = starts[:, None] + np.arange(nbin + 1)[None, :] * dt
    return np.stack([np.diff(np.searchsorted(s, edges, side="left"), axis=1)
                     for s in trains], axis=2).astype(float)


def lag_autocorrelation(x, max_steps):
    """Across-trial Pearson R for each bin pair, then average equal-lag pairs.

    Input trials x bins x variables. Means/variances are specific to each
    variable and time bin. No trial concatenation, temporal smoothing, or R(0).
    """
    if x.ndim != 3 or x.shape[0] < 3:
        raise ValueError("Need >=3 trials in a trials x bins x variables array.")
    z = x - x.mean(axis=0, keepdims=True)
    norm = np.sqrt(np.sum(z * z, axis=0))
    z = np.divide(z, norm[None], out=np.full_like(z, np.nan), where=norm[None] > 0)
    curves, counts = [], []
    for k in range(1, max_steps + 1):
        r = np.sum(z[:, :-k] * z[:, k:], axis=0)
        n = np.isfinite(r).sum(axis=0)
        curves.append(np.divide(np.nansum(r, axis=0), n,
                                out=np.full(x.shape[2], np.nan), where=n > 0))
        counts.append(n)
    return np.asarray(curves).T, np.asarray(counts).T


def exponential(t, amplitude, tau_ms, offset):
    return amplitude * np.exp(-np.asarray(t) / tau_ms) + offset


def fit_decay(lags, acf, start=50, stop=None, r2_min=.5, refine=True):
    """Profile A and C analytically and optimize positive tau on a log grid.

    Model R(t)=A exp(-t/tau)+C, A>0; free C. Zero lag is absent.
    A grid avoids dependence on an arbitrary nonlinear initial guess.
    Invalid fits retain raw parameters but tau_ms is NaN.
    """
    lag, y = np.asarray(lags), np.asarray(acf)
    use = np.isfinite(y) & (lag >= start) & (lag <= (np.inf if stop is None else stop))
    x, y = lag[use], y[use]
    empty = dict(tau_ms=np.nan, tau_raw_ms=np.nan, amplitude=np.nan, offset=np.nan,
                 r2=np.nan, rmse=np.nan, accepted=False, reason="insufficient_lags",
                 n_lags=len(x), fit_start_ms=start)
    if len(x) < 5:
        return empty
    centered = y-y.mean()
    sst = centered @ centered
    if sst < 1e-16:
        return {**empty, "reason": "flat_acf"}
    grid = np.linspace(np.log(5.), np.log(2000.), 240)
    def profile(log_tau):
        e = np.exp(-x[None, :] / np.exp(np.atleast_1d(log_tau))[:, None])
        ec = e - e.mean(axis=1, keepdims=True)
        a = np.maximum((ec @ centered) / np.maximum((ec*ec).sum(axis=1), 1e-30), 0)
        c = y.mean() - a * e.mean(axis=1)
        err = ((a[:, None] * e + c[:, None] - y)**2).sum(axis=1)
        return err, a, c
    errors, _, _ = profile(grid)
    i = int(errors.argmin())
    best = grid[i]
    if refine and 0 < i < len(grid)-1:
        opt = minimize_scalar(lambda v: profile(v)[0][0], bounds=(grid[i-1], grid[i+1]),
                              method="bounded", options={"xatol": 1e-8})
        best = opt.x
    errors, amplitude, offset = profile(best)
    tau, a, c = float(np.exp(best)), float(amplitude[0]), float(offset[0])
    r2 = float(1-errors[0]/sst)
    reason = "ok"
    if tau <= 5.05 or tau >= 1980:
        reason = "tau_boundary"
    elif a <= 1e-6:
        reason = "nonpositive_amplitude"
    elif abs(c) > 1 or a > 2:
        reason = "implausible_parameters"
    elif r2 < r2_min:
        reason = "poor_fit_R2"
    return dict(tau_ms=tau if reason == "ok" else np.nan, tau_raw_ms=tau,
                amplitude=a, offset=c, r2=r2, rmse=float(np.sqrt(errors[0]/len(x))),
                accepted=reason == "ok", reason=reason, n_lags=len(x), fit_start_ms=start)


def pca_curves(counts, train, test, max_steps, scale=True, subset=None):
    """Training-only PCA; across-trial ACF on held-out projected counts."""
    x = counts if subset is None else counts[:, :, subset]
    mean = x[train].mean(axis=0, keepdims=True)
    residual = x - mean
    sd = residual[train].reshape(-1, x.shape[-1]).std(axis=0, ddof=1)
    keep = sd > 1e-10
    if keep.sum() < 3:
        return None
    residual = residual[:, :, keep]
    if scale:
        residual = residual / sd[keep]
    flat = residual[train].reshape(-1, keep.sum())
    covariance = flat.T @ flat / (len(flat)-1)
    ev, vectors = np.linalg.eigh(covariance)
    order = np.argsort(ev)[::-1]
    ev, vectors = ev[order], vectors[:, order[:3]]
    scores = residual[test] @ vectors
    acf, _ = lag_autocorrelation(scores, max_steps)
    weights = ev[:3] / ev[:3].sum()
    return dict(acf=acf, top3=weights @ acf, explained=ev[:3]/ev.sum(),
                n_units=int(keep.sum()))


def extract(data, out):
    curves, fits, unit_qc, trial_qc, recording_qc, pc_rows, unit_curves = [], [], [], [], [], [], []
    manifest = []
    for folder in discover(data):
        mouse = int(folder.name)
        times, ids, areas, trains, trials = load_recording(folder)
        for name in ("spikes.npy", "clusters.npy", "brain_area.npy", "trial_data.csv"):
            f = folder/name
            manifest.append(dict(mouse=mouse, file=str(f), bytes=f.stat().st_size,
                                 sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        cached = {}
        for variant, cfg in CONFIGS.items():
            key = (cfg["window"], cfg["dt"])
            if key not in cached:
                starts, tq = baseline_trials(trials, times.min(), times.max(), cfg["window"])
                tq["mouse"], tq["window_s"] = mouse, cfg["window"]
                # Trial QC need not be repeated for different bin widths.
                if cfg["dt"] == .05:
                    trial_qc.extend(tq.to_dict("records"))
                if len(starts) < 30:
                    raise ValueError(f"Mouse {mouse}: fewer than 30 baseline trials")
                all_counts = bin_trials(trains, starts, cfg["window"], cfg["dt"])
                cached[key] = (starts, all_counts)
            starts, all_counts = cached[key]
            rng = np.random.default_rng(SEED + mouse)
            perm = rng.permutation(len(starts))
            train, test = perm[:len(perm)//2], perm[len(perm)//2:]
            max_steps = int(round(cfg["max_lag"] / (1000*cfg["dt"])))
            lags = 1000*cfg["dt"]*np.arange(1, max_steps+1)
            for area in AREAS:
                mask = areas == area
                x = all_counts[:, :, mask]
                total = x.sum(axis=(0, 1))
                rate = total / (len(starts)*cfg["window"])
                variable = (x.var(axis=0) > 0).all(axis=0)
                eligible = (rate >= 1.) & (total >= 50) & variable
                if variant == "primary":
                    for cid, n, r, v, ok in zip(ids[mask], total, rate, variable, eligible):
                        unit_qc.append(dict(mouse=mouse, brain_area=area, cluster_id=int(cid),
                                            n_baseline_spikes=int(n), rate_Hz=r, all_bins_variable=bool(v),
                                            eligible=bool(ok)))
                    recording_qc.append(dict(mouse=mouse, brain_area=area, n_trials=len(starts),
                                              n_train=len(train), n_test=len(test), n_units=int(mask.sum()),
                                              n_eligible=int(eligible.sum()), spike_min_s=float(times.min()),
                                              spike_max_s=float(times.max())))
                if not eligible.any():
                    raise ValueError(f"No eligible units: mouse {mouse}, area {area}, {variant}")
                x = x[:, :, eligible]
                acfs, _ = lag_autocorrelation(x, max_steps)
                if variant == "primary":
                    for cid, acf in zip(ids[mask][eligible], acfs):
                        unit_curves.extend(dict(mouse=mouse, brain_area=area, cluster_id=int(cid),
                                                lag_ms=lag, acf=r) for lag, r in zip(lags, acf))
                local = {"classical": (acfs.mean(axis=0), int(eligible.sum()))}
                if variant != "fit_from_100ms":
                    for scale, method in ((True, "PCA_PC1"), (False, "PCA_counts_PC1")):
                        pca = pca_curves(x, train, test, max_steps, scale=scale)
                        if pca is None:
                            continue
                        local[method] = (pca["acf"][0], 1)
                        if scale:
                            local["PCA_top3"] = (pca["top3"], 1)
                            for pc, (acf, ev) in enumerate(zip(pca["acf"], pca["explained"]), 1):
                                pc_rows.append(dict(variant=variant, mouse=mouse, brain_area=area, pc=pc,
                                                    explained_variance_ratio=ev, n_units=pca["n_units"],
                                                    **fit_decay(lags, acf, cfg["fit_start"])))
                    # Fixed count across all areas: average held-out PC1 ACFs
                    # from five independently sampled sets of five eligible units.
                    if x.shape[-1] >= 5:
                        subs = []
                        for repeat in range(5):
                            subset = np.random.default_rng(SEED+1000*mouse+100*area+repeat).choice(
                                x.shape[-1], 5, replace=False)
                            pca = pca_curves(x, train, test, max_steps, subset=subset)
                            if pca is not None:
                                subs.append(pca["acf"][0])
                        if subs:
                            local["PCA_matched5_PC1"] = (np.mean(subs, axis=0), 1)
                for method, (acf, weight) in local.items():
                    fits.append(dict(variant=variant, method=method, mouse=mouse, brain_area=area,
                                     n_trials=len(starts), n_units=x.shape[-1],
                                     **fit_decay(lags, acf, cfg["fit_start"])))
                    curves.extend(dict(variant=variant, method=method, mouse=mouse, brain_area=area,
                                       lag_ms=lag, acf=r, weight=weight) for lag, r in zip(lags, acf))
        print(f"Baseline ACF/PCA complete: mouse {mouse}", flush=True)
    frames = {"recording_acf": curves, "recording_fits": fits, "unit_qc": unit_qc,
              "trial_qc": trial_qc, "recording_qc": recording_qc, "pc_fits": pc_rows,
              "unit_acf": unit_curves, "input_manifest": manifest}
    for name, records in frames.items():
        pd.DataFrame(records).to_csv(out/f"{name}.csv", index=False)
    return pd.DataFrame(curves), pd.DataFrame(fits)


def bootstrap_group(frame, start, n_boot=N_BOOT, equal_mouse=False):
    """Paired mouse resampling; refit the pooled ACF in every bootstrap draw.

    Primary classical weights reproduce equal neuron weights, not spike-count
    weights. PCA uses equal mouse weights. The same mouse draw is used in all
    areas, preserving pairing. No individual-neuron fit selection is used.
    """
    lags = np.sort(frame.lag_ms.unique())
    matrices, weights = [], []
    common = sorted(set.intersection(*(set(frame.loc[frame.brain_area == a, "mouse"])
                                       for a in AREAS)))
    if len(common) < 3:
        raise ValueError("Need at least three common mice for pooled inference")
    for area in AREAS:
        g = frame[(frame.brain_area == area) & frame.mouse.isin(common)]
        matrices.append(g.pivot(index="mouse", columns="lag_ms", values="acf").loc[common, lags].to_numpy())
        w = g.groupby("mouse").weight.first().loc[common].to_numpy()
        weights.append(np.ones_like(w) if equal_mouse else w)
    boot_ids = np.random.default_rng(SEED).integers(0, len(common), size=(n_boot, len(common)))
    draws = np.full((n_boot, 3), np.nan)
    summaries, pooled_curves = [], []
    for j, area in enumerate(AREAS):
        m, w = matrices[j], weights[j]
        pooled = np.average(m, axis=0, weights=w)
        point = fit_decay(lags, pooled, start)
        bs = (m[boot_ids]*w[boot_ids, None]).sum(axis=1) / w[boot_ids].sum(axis=1)[:, None]
        for k, y in enumerate(bs):
            draws[k, j] = fit_decay(lags, y, start, refine=False)["tau_ms"]
        valid = np.isfinite(draws[:, j])
        fraction = valid.mean()
        ci = np.quantile(draws[valid, j], [.025, .975]) if fraction >= .8 else [np.nan, np.nan]
        summaries.append(dict(brain_area=area, n_mice=len(common), n_boot=n_boot,
                              bootstrap_valid_fraction=fraction, ci_low_ms=ci[0], ci_high_ms=ci[1], **point))
        for i, lag in enumerate(lags):
            pooled_curves.append(dict(brain_area=area, lag_ms=lag, acf=pooled[i],
                                      ci_low=np.quantile(bs[:, i], .025),
                                      ci_high=np.quantile(bs[:, i], .975),
                                      fitted=exponential(lag, point["amplitude"], point["tau_raw_ms"], point["offset"])))
    comparisons = []
    for i, j in combinations(range(3), 2):
        good = np.isfinite(draws[:, i]) & np.isfinite(draws[:, j])
        delta = draws[good, i] - draws[good, j]
        q = np.quantile(delta, [.025, .975, .05/6, 1-.05/6]) if good.mean() >= .8 else [np.nan]*4
        comparisons.append(dict(area_a=AREAS[i], area_b=AREAS[j], n_mice=len(common),
                                difference_ms=summaries[i]["tau_ms"]-summaries[j]["tau_ms"],
                                ci_low_ms=q[0], ci_high_ms=q[1],
                                simultaneous_low_ms=q[2], simultaneous_high_ms=q[3],
                                bootstrap_valid_fraction=good.mean()))
    return summaries, comparisons, pooled_curves


def summarize(curves, fits, out, n_boot=N_BOOT):
    summaries, pairs, pooled = [], [], []
    for (variant, method), g in curves.groupby(["variant", "method"]):
        r, p, c = bootstrap_group(g, CONFIGS[variant]["fit_start"], n_boot)
        for records, dest in ((r, summaries), (p, pairs), (c, pooled)):
            dest.extend(dict(variant=variant, method=method, **row) for row in records)
        print(f"Bootstrap complete: {variant}, {method}", flush=True)
    # Equal-mouse pooling addresses unequal neuron samples across animals.
    g = curves[(curves.variant == "primary") & (curves.method == "classical")]
    r, p, c = bootstrap_group(g, 50, n_boot, equal_mouse=True)
    for records, dest in ((r, summaries), (p, pairs), (c, pooled)):
        dest.extend(dict(variant="equal_mouse", method="classical", **row) for row in records)
    # Cross-method comparison also needs identical mouse inclusion.
    pc = curves[(curves.variant == "primary") & (curves.method == "PCA_PC1")]
    common_pc = set.intersection(*(set(pc.loc[pc.brain_area == a, "mouse"]) for a in AREAS))
    r, p, c = bootstrap_group(g[g.mouse.isin(common_pc)], 50, n_boot, equal_mouse=True)
    for records, dest in ((r, summaries), (p, pairs), (c, pooled)):
        dest.extend(dict(variant="pca_cohort", method="classical", **row) for row in records)
    summary, pairs, pooled = pd.DataFrame(summaries), pd.DataFrame(pairs), pd.DataFrame(pooled)
    summary.to_csv(out/"area_summary.csv", index=False)
    pairs.to_csv(out/"paired_comparisons.csv", index=False)
    pooled.to_csv(out/"pooled_acf.csv", index=False)
    agreement = []
    primary = fits[fits.variant == "primary"]
    for method in METHODS[1:]:
        for mouse in sorted(primary.mouse.unique()):
            c = primary[(primary.mouse == mouse) & (primary.method == "classical")].set_index("brain_area").tau_ms.reindex(AREAS)
            p = primary[(primary.mouse == mouse) & (primary.method == method)].set_index("brain_area").tau_ms.reindex(AREAS)
            valid = c.notna().all() and p.notna().all()
            agreement.append(dict(mouse=mouse, method=method, complete=valid,
                                    spearman_rho=float(spearmanr(c, p).statistic) if valid else np.nan,
                                    same_shortest=bool(c.idxmin() == p.idxmin()) if valid else np.nan))
    pd.DataFrame(agreement).to_csv(out/"ordering_agreement.csv", index=False)
    return summary, pairs, pooled


def plot_results(summary, curves, fits, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex="row")
    for row, method in enumerate(("classical", "PCA_PC1")):
        for col, area in enumerate(AREAS):
            ax = axes[row, col]
            g = curves[(curves.variant == "primary") & (curves.method == method) & (curves.brain_area == area)]
            f = summary[(summary.variant == "primary") & (summary.method == method) & (summary.brain_area == area)].iloc[0]
            ax.fill_between(g.lag_ms, g.ci_low, g.ci_high, color=COLORS[area], alpha=.2)
            ax.plot(g.lag_ms, g.acf, "o", color=COLORS[area], label="Pooled ACF")
            ax.plot(g.lag_ms, g.fitted, "k--", label="Exponential fit")
            ax.axhline(0, color="gray", lw=.6)
            ax.set(title=f"{method}, area {area}: raw tau={f.tau_raw_ms:.1f} ms\nR2={f.r2:.2f}; {f.reason}",
                   xlabel="Lag (ms)", ylabel="Across-trial correlation")
            if row == col == 0:
                ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/"autocorrelation_fits.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, method in zip(axes, ("classical", "PCA_PC1", "PCA_top3")):
        s = summary[(summary.variant == "primary") & (summary.method == method)]
        w = fits[(fits.variant == "primary") & (fits.method == method)].pivot(index="mouse", columns="brain_area", values="tau_ms")
        for _, mouse in w.iterrows():
            ax.plot(w.columns, mouse, color="gray", alpha=.35, lw=.8)
        for _, r in s.iterrows():
            if np.isfinite(r.tau_ms):
                # Percentile bootstrap intervals need not contain the point estimate.
                ax.plot([r.brain_area]*2, [r.ci_low_ms, r.ci_high_ms], color=COLORS[r.brain_area], lw=2)
                ax.plot(r.brain_area, r.tau_ms, "o", color=COLORS[r.brain_area], ms=8)
        ax.set(title=method, xticks=AREAS, xlabel="Brain area", ylabel="Timescale (ms)", yscale="log")
    fig.suptitle("Pooled estimates and mouse-bootstrap 95% CIs; gray lines: accepted mouse fits")
    fig.tight_layout(); fig.savefig(out/"timescale_comparison.png", dpi=170); plt.close(fig)
    pc = pd.read_csv(out/"pc_fits.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for area in AREAS:
        g = pc[(pc.variant == "primary") & (pc.brain_area == area)]
        ev = g.groupby("pc").explained_variance_ratio.mean()
        axes[0].plot(ev.index, 100*ev, "o-", color=COLORS[area], label=f"Area {area}")
        for pc_id in (1, 2, 3):
            vals = g[g.pc == pc_id].tau_ms.dropna()
            axes[1].scatter(np.full(len(vals), pc_id+(area-2)*.12), vals, color=COLORS[area], alpha=.6, s=17)
    axes[0].set(xlabel="PC", xticks=[1, 2, 3], ylabel="Mean training variance explained (%)")
    axes[1].set(xlabel="PC (offset by area)", xticks=[1, 2, 3], ylabel="Accepted held-out tau (ms)", yscale="log")
    axes[0].legend(); fig.tight_layout(); fig.savefig(out/"pca_components.png", dpi=170); plt.close(fig)


def report(summary, pairs, fits, out):
    qc = pd.read_csv(out/"recording_qc.csv")
    tq = pd.read_csv(out/"trial_qc.csv")
    unit = pd.read_csv(out/"unit_qc.csv")
    pc = pd.read_csv(out/"pc_fits.csv")
    agreement = pd.read_csv(out/"ordering_agreement.csv")
    primary = summary[summary.variant == "primary"]
    classical = primary[primary.method == "classical"].sort_values("brain_area")
    accepted = classical[classical.accepted & classical.ci_low_ms.notna()]
    winner = int(accepted.loc[accepted.tau_ms.idxmin(), "brain_area"]) if len(accepted) == 3 else None
    supported = winner is not None
    if winner is not None:
        for _, row in pairs[(pairs.variant == "primary") & (pairs.method == "classical")].iterrows():
            if row.area_a == winner:
                supported &= bool(row.simultaneous_high_ms < 0)
            elif row.area_b == winner:
                supported &= bool(row.simultaneous_low_ms > 0)
    if winner is None:
        answer = "**Q10: Not enough reliable exponential-decay evidence to identify a shortest area.** At least one pooled classical fit or its bootstrap interval fails the prespecified quality criteria."
    elif supported:
        answer = f"**Q10: Brain area {winner} has the shortest estimated classical baseline timescale.** Its paired differences from both other areas exclude zero with Bonferroni-adjusted bootstrap intervals."
    else:
        answer = f"**Q10: Area {winner} has the shortest classical point estimate, but the data do not establish a uniquely shortest area.** For the questionnaire, choose **Not enough data / no differences**; uncertainty does not demonstrate equality."
    columns = ["method", "brain_area", "n_mice", "tau_ms", "ci_low_ms", "ci_high_ms", "r2", "reason", "bootstrap_valid_fraction"]
    nice = primary[primary.method.isin(["classical", "PCA_PC1", "PCA_top3"])][columns]
    statuses = fits[fits.variant == "primary"].groupby(["method", "brain_area", "reason"]).size().rename("n_mouse_fits").reset_index()
    counts = qc.groupby("brain_area").agg(n_mice=("mouse", "nunique"), recorded_units=("n_units", "sum"), eligible_units=("n_eligible", "sum"), min_trials=("n_trials", "min"), max_trials=("n_trials", "max"))
    sensitivity = summary[["variant", "method", "brain_area", "tau_ms", "r2", "reason", "bootstrap_valid_fraction"]]
    ranks = []
    for (variant, method), g in summary.groupby(["variant", "method"]):
        valid = g.accepted.all() and g.tau_ms.notna().all()
        ranks.append(dict(variant=variant, method=method,
                          ordering=" < ".join(g.sort_values("tau_ms").brain_area.astype(str)) if valid else "unresolved (invalid fit)",
                          reliable_intervals=bool((g.bootstrap_valid_fraction >= .8).all())))
    rank_table = pd.DataFrame(ranks)
    rank_table.to_csv(out/"area_orderings.csv", index=False)
    agreement_rows = []
    for method, g in agreement.groupby("method"):
        valid = g[g.complete]
        agreement_rows.append(dict(method=method, complete_mice=len(valid),
                                    same_shortest_fraction=valid.same_shortest.mean() if len(valid) else np.nan,
                                    mean_spearman_rho=valid.spearman_rho.mean() if len(valid) else np.nan))
    ev = pc[pc.variant == "primary"].groupby(["brain_area", "pc"]).agg(
        mean_variance_explained=("explained_variance_ratio", "mean"),
        valid_decay_fits=("accepted", "sum"), total_fits=("accepted", "size")).reset_index()
    td = tq[tq.window_s == .5]
    c = classical.set_index("brain_area")
    contrast13 = pairs[(pairs.variant == "primary") & (pairs.method == "classical")
                       & (pairs.area_a == 1) & (pairs.area_b == 3)].iloc[0]
    narrative = (f"Classical area 1: **{c.loc[1, 'tau_ms']:.1f} ms** "
                 f"(95% CI {c.loc[1, 'ci_low_ms']:.1f}-{c.loc[1, 'ci_high_ms']:.1f}); "
                 f"area 3: **{c.loc[3, 'tau_ms']:.1f} ms** "
                 f"(95% CI {c.loc[3, 'ci_low_ms']:.1f}-{c.loc[3, 'ci_high_ms']:.1f}). "
                 f"Their paired area 1 minus area 3 difference is {contrast13.difference_ms:.1f} ms "
                 f"(95% CI {contrast13.ci_low_ms:.1f} to {contrast13.ci_high_ms:.1f}). "
                 f"Area 2's raw fitted tau is {c.loc[2, 'tau_raw_ms']:.0f} ms "
                 f"(R2={c.loc[2, 'r2']:.3f}; {c.loc[2, 'reason']}); a boundary value is not a valid timescale estimate.")
    comparisons_text = []
    for variant, method in (("primary", "classical"), ("bins_25ms", "classical"),
                            ("baseline_1s", "classical"), ("primary", "PCA_PC1"),
                            ("primary", "PCA_top3")):
        valid = summary[(summary.variant == variant) & (summary.method == method)
                        & summary.accepted]
        if len(valid):
            best = valid.loc[valid.tau_ms.idxmin()]
            comparisons_text.append(f"{variant}/{method}: area {int(best.brain_area)} "
                                    f"({best.tau_ms:.1f} ms)")
    cohort_n = int(primary[primary.method == "PCA_PC1"].n_mice.min())
    text = f"""# Q10: Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

{answer}

Areas are anonymized as 1, 2 and 3 in the supplied metadata. Anatomical names cannot be inferred from the ranking. All timescales below are in **milliseconds**.

## Quantitative answer

{narrative}

{nice.to_markdown(index=False, floatfmt='.3f')}

These are exponential fits to pooled autocorrelations, **not means of fitted single-neuron taus**. Classical pooling gives every eligible neuron equal weight. PCA pooling gives every mouse equal weight. CIs resample whole mice with the same draw in all areas and refit the pooled decay (2,000 draws by default). This is the direct area-specific estimate requested in Q10; a mouse-level estimate appears separately in `recording_fits.csv`.

![Area timescales](timescale_comparison.png)

## Data and baseline selection

The supplied documentation states that spike timestamps and trial events are in seconds on an aligned clock, and identifies 18 mice with simultaneous recordings in three anonymized areas. Primary baseline is **[stim_start - 0.5 s, stim_start)**, accepted only if wholly after trial_start. This operational baseline is an attentive prestimulus foreperiod, not unrestricted resting activity.

{counts.to_markdown(floatfmt='.0f')}

Of {len(td)} trial rows, {int((td.status == 'ok').sum())} provide accepted 500-ms windows. Rejection reasons are exclusive, applied in the order listed below. Duplicated stimulus times retain only their first otherwise valid occurrence; overlapping baselines are discarded. Outcome and trial-end order are validated to reject malformed trial records. All areas use identical selected trials within a mouse.

{td.groupby('status').size().rename('trial_rows').to_frame().to_markdown()}

The observed global spike range supplies a conservative coverage check, not a verified acquisition start/end. Negative timestamps outside selected trials do not require shifting. The known LFP/spike-duration inconsistency in mouse 12 is irrelevant to this spike-only analysis; no LFP duration is used. `trial_qc.csv` preserves every decision for both baseline lengths. No unprovided spike-sorting quality labels are claimed.

## Primary method: classical intrinsic timescale

1. Count spikes in ten non-overlapping 50-ms bins per baseline trial. Keep neurons with baseline rate >=1 Hz, >=50 baseline spikes, and nonzero across-trial count variance in every bin. Selection is independent of decay-fit success; {int(unit.eligible.sum())}/{len(unit)} recorded neurons pass.
2. For each neuron, correlate counts in bins i and j **across trials**, using bin-specific means and variances. Average correlations over bin pairs sharing a lag. This removes the mean trial-aligned firing profile and does not join separate trials into a continuous spike train.
3. Pool neuron autocorrelations within each area; fit **R(lag) = A exp(-lag/tau) + C** at positive lags 50-400 ms. With a fixed complete lag grid and equal lag weights, least-squares fitting the pooled mean is equivalent, for the fitted parameters, to fitting all neuron-lag observations with equal neuron weights. No spike-train pooling and no averaging of neuron-specific tau estimates occur.
4. Fit a positive amplitude and a free offset (equivalent to Murray's A[exp(-lag/tau)+B] when A>0). Profile the linear parameters over a dense log-tau grid from 5 to 2,000 ms, then refine the optimum. Require >=5 lags, R2>=0.5, positive amplitude, |C|<=1, A<=2, and no tau boundary (<=5.05 or >=1,980 ms). Failed fits remain in diagnostic files with raw parameters; accepted tau is missing. A fixed lag window makes the primary comparison reproducible; a later start at 100 ms tests sensitivity to early refractoriness/adaptation.
5. Resample mice, carrying all their neurons together, to get pooled-area CIs and paired area differences. The fitting criterion is reapplied in every draw. Intervals are reported only when >=80% of draws are valid; they are **conditional on accepted fits**, and the valid fraction is always shown. These CIs capture between-mouse sampling variation, not all uncertainty within each recording.

This follows the across-trial autocorrelation and area-level exponential approach of [Murray et al. (2014)](https://www.nature.com/articles/nn.3862), with explicit adaptations for this dataset: 500-ms stimulus-aligned baselines, a fixed lag range, explicit unit/fit QC, and mouse-cluster resampling. It is not an exact reproduction of their foreperiod lengths or fit-start selection. The Q7 ACG peak-latency feature is not reused: it is a different quantity from exponential decay tau.

![ACF fits](autocorrelation_fits.png)

## Secondary method: PCA population timescales

Split the same baseline trials into random 50% training and 50% held-out sets (fixed seed per mouse, shared across areas). For each mouse and area, subtract training-derived bin-specific mean counts; standardize each neuron by its training residual SD. Fit PCA to the training trials x bins matrix using its neuron covariance. Apply those loadings to held-out residual counts. Estimate each of the top three score autocorrelations **across held-out trials**, and fit their decays using the same lag window/model/QC as the classical method. No temporal smoothing is used; component signs do not affect ACFs.

PC1 is the prespecified population comparison. `PCA_top3` fits the pooled leading-component ACF, weighted within each mouse by the components' training explained variance normalized over PC1-3; it is not a weighted mean of component taus. Classical uses all selected trials; PCA sacrifices half for independent loading estimation. PCA preferentially describes high-variance collective modes and need not reproduce the single-neuron ordering. PCs are ordered by training variance, not by timescale, and individual PC identities need not align across mice.

PCA requires at least three neurons with variable training residuals. Primary PCA area pooling uses the same **{cohort_n} common mice** in all three areas; single-component diagnostics below include every individually available mouse/area fit. The `pca_cohort` classical sensitivity uses exactly those common PCA mice and equal mouse weights, enabling a comparison with aligned cohorts and weighting.

{ev.to_markdown(index=False, floatfmt='.3f')}

![PCA components](pca_components.png)

Pooled rankings (short to long) and sensitivity results:

The smallest **accepted point estimate** in each selected analysis is: {'; '.join(comparisons_text)}. These partial rankings omit invalid fits and cannot establish a complete hierarchy. A change in the smallest accepted area across baseline/binning or component choices argues against a robust shortest-area conclusion.

{rank_table.to_markdown(index=False)}

Within-mouse agreement is assessed only where all three areas have accepted classical and population fits. Spearman rho is descriptive with only three areas, not a well-powered independent hierarchy test; excluded mice can make this subset unrepresentative.

{pd.DataFrame(agreement_rows).to_markdown(index=False, floatfmt='.3f')}

## Paired uncertainty and strength of the conclusion

Differences are tau(area A) - tau(area B), in ms. The 95% intervals are pointwise. Simultaneous intervals use percentile tails 0.05/6 and 1-0.05/6 (98.33% for each of three contrasts), giving an approximate Bonferroni familywise 95% comparison **within a method**. Sensitivity analyses are exploratory and are not additional confirmatory tests. A shortest-area claim requires valid primary fits, usable intervals, and simultaneous differences below zero versus both competitors.

{pairs[(pairs.variant == 'primary') & pairs.method.isin(['classical', 'PCA_PC1', 'PCA_top3'])].to_markdown(index=False, floatfmt='.3f')}

Bootstrap intervals and Bonferroni coverage are approximate, especially at n=18 and when decay fits fail. Conditioning on fit success can bias intervals; a high failure fraction is evidence against interpreting a precise tau. Failure to separate areas is not proof of equal timescales. Point estimates cannot replace uncertainty when answering Q10.

## Fit diagnostics and sensitivity

{statuses.to_markdown(index=False)}

Prespecified checks: 25-ms bins (same fitted lag range); 1-s baselines and lags to 800 ms (different, longer-foreperiod trial subset); omit the 50-ms lag; equal-mouse rather than equal-neuron classical pooling; count-covariance PCA without neuron standardization; and PCA with five randomly selected eligible neurons per area, averaging PC1 ACFs from five subsets. An additional cohort check repeats equal-mouse classical pooling on exactly the primary PCA cohort. Matched-five comparisons include only mice with >=5 eligible neurons in every area; their cohort size is in `area_summary.csv`. PCA variants change the estimand as well as checking robustness.

{sensitivity.to_markdown(index=False, floatfmt='.3f')}

## Interpretation and limitations

The classical estimate directly addresses Q10; PCA is a separate test of collective dynamics. Agreement of their orderings supports a shared pattern but does not validate a cellular or synaptic mechanism. Disagreement can arise from neuron weighting, population size, correlated modes, or uncertainty. With a 500-ms baseline and 50-ms bins, very fast decay and decay substantially longer than the fit horizon are weakly resolved. Large offsets, boundaries, low R2, oscillatory/nonmonotonic ACFs, and bootstrap failures should be read alongside any ranking. One exponential is a model summary, not proof that all neurons or components share one timescale.

Prestimulus activity can depend on anticipation, behavior, arousal and trial history; bin-specific mean removal does not remove condition-dependent covariance or all drift. Baseline selection excludes short foreperiods, and 1-s sensitivity selects a different trial set. Low-rate exclusion, sparse area samples, spike-sorting quality and state effects limit generalization. Random train/test splitting can retain slow across-trial dependencies. No new anatomical label, intrinsic membrane constant, or causal hierarchy is inferred.

## Reproduction and files

Open `Q10.ipynb`, or run `python q10_analysis.py --data PATH --out q10_results`. The notebook can display supplied results without raw data, or recompute them. Raw data and existing Q1-Q9 outputs are never modified. `q10_analysis.py` contains the full implementation; `build_q10_notebook.py` builds and executes the notebook. Dependencies: NumPy, pandas, SciPy, matplotlib, threadpoolctl, tabulate, nbformat, nbclient and a Python Jupyter kernel. `provenance.json` records configuration, versions and source hashes; `input_manifest.csv` hashes all raw spike, cluster, area and trial inputs. `unit_acf.csv`, `recording_acf.csv`, `pooled_acf.csv`, `recording_fits.csv`, `pc_fits.csv`, QC tables, paired contrasts and ordering tables permit independent inspection.

Reference: Murray JD et al. (2014), *A hierarchy of intrinsic timescales across primate cortex*, Nature Neuroscience 17, 1661-1663. [DOI](https://doi.org/10.1038/nn.3862); [author-hosted full text and methods](https://www.cns.nyu.edu/wanglab/publications/pdf/murray.nn2014.pdf). Dataset conventions were checked against the locally supplied `data_structure.pdf` (pp. 1-3); the original Q10 wording is in `questionnaire.pdf` (p. 10).
"""
    (out/"report.md").write_text(text, encoding="utf-8")
    print(answer, flush=True)


def main(data=DATA, out=OUT, n_boot=N_BOOT, reuse=False):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if reuse:
            curves = pd.read_csv(out/"recording_acf.csv")
            fits = pd.read_csv(out/"recording_fits.csv")
        else:
            curves, fits = extract(data, out)
        summary, pairs, pooled = summarize(curves, fits, out, n_boot)
        plot_results(summary, pooled, fits, out)
        report(summary, pairs, fits, out)
    sources = [ROOT/"q10_analysis.py", ROOT/"build_q10_notebook.py"]
    provenance = dict(dataset=str(data), seed=SEED, n_boot=n_boot, configs=CONFIGS,
                      python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                      unit_selection="baseline >=1Hz; >=50 spikes; every bin variable",
                      fit_qc="R2>=0.5; 5.05<tau<1980ms; A>1e-6; A<=2; abs(C)<=1; >=5 lags",
                      source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()})
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return summary, pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--bootstrap", type=int, default=N_BOOT)
    parser.add_argument("--reuse", action="store_true", help="Reuse previously extracted ACFs")
    args = parser.parse_args()
    main(args.data, args.out, args.bootstrap, args.reuse)
