"""Q11: trial-only, nested cross-validated decoding of variable_A.

Raw inputs are read only. Run this script, then build_q11_notebook.py.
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
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = Path(r"C:\Users\Admin\Documents\Barcelona_Hackathon\dataset")
OUT = ROOT / "q11_results"
SEED = 11
AREAS = (1, 2, 3)
PHASES = ("foreperiod", "stimulus_to_outcome", "outcome_to_end")
CANDIDATES = PHASES + ("all_phases",)
EVENTS = ("trial_start", "stim_start", "outcome", "trial_end")
COLORS = ("#3575b5", "#dd8132", "#459960")


def discover(data):
    folders = sorted({f.parent for pattern in ("*/spikes.npy", "*/*/spikes.npy")
                      for f in Path(data).glob(pattern) if f.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    if not folders or len({p.name for p in folders}) != len(folders):
        raise ValueError("Expected unique numeric recording folders.")
    return folders


def trial_qc(trials, spike_min, spike_max, max_phase=30.):
    """Label-independent timing QC; retained intervals cannot include an ITI."""
    v = trials[list(EVENTS)].to_numpy(float)
    reason = np.full(len(v), "ok", dtype=object)
    def reject(mask, label):
        reason[(reason == "ok") & mask] = label
    reject(~np.isfinite(v).all(axis=1), "nonfinite_event")
    reject(~(np.diff(v, axis=1) > 0).all(axis=1), "invalid_event_order")
    reject(trials.trial_start.duplicated().to_numpy(), "duplicate_trial_start")
    reject(trials.stim_start.duplicated().to_numpy(), "duplicate_stimulus")
    reject(~trials.variable_A.isin([0, 1]).to_numpy(), "invalid_A")
    reject((v[:, 0] < spike_min) | (v[:, 3] > spike_max), "outside_observed_spike_span")
    # Compare with the next distinct finite trial start, including rejected rows.
    starts = np.unique(v[np.isfinite(v[:, 0]), 0])
    next_idx = np.searchsorted(starts, v[:, 0], side="right")
    following = np.full(len(v), np.inf)
    use = next_idx < len(starts)
    following[use] = starts[next_idx[use]]
    reject(v[:, 3] > following + 1e-9, "overlaps_next_trial")
    reject((np.diff(v, axis=1) > max_phase).any(axis=1), "phase_longer_than_cap")
    out = pd.DataFrame(dict(trial_row=np.arange(len(v)), status=reason,
                            variable_A=trials.variable_A.to_numpy()))
    for i, name in enumerate(EVENTS):
        out[name] = v[:, i]
    return out


def load_recording(folder):
    spikes = np.load(folder / "spikes.npy").ravel()
    clusters = np.load(folder / "clusters.npy").ravel()
    # This trusted local metadata dictionary is the only pickle-enabled input.
    meta = np.load(folder / "brain_area.npy", allow_pickle=True).item()
    ids, areas = np.asarray(meta["cluster_id"]).ravel(), np.asarray(meta["brain_area"]).ravel()
    if (not len(spikes) or len(spikes) != len(clusters) or not np.isfinite(spikes).all()
            or len(ids) != len(areas) or len(np.unique(ids)) != len(ids)
            or not np.isin(clusters, ids).all() or not np.isin(areas, AREAS).all()):
        raise ValueError(f"Invalid spike metadata: {folder}")
    order = np.argsort(clusters, kind="stable")
    c, s = clusters[order], spikes[order]
    trains = [np.sort(s[np.searchsorted(c, cid, side="left"):
                        np.searchsorted(c, cid, side="right")]) for cid in ids]
    trials = pd.read_csv(folder / "trial_data.csv")
    qc = trial_qc(trials, float(spikes.min()), float(spikes.max()))
    keep = qc.status.eq("ok").to_numpy()
    # Sort chronologically without losing source row numbers.
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(trials.trial_start.to_numpy()[rows], kind="stable")]
    return ids, areas.astype(int), trains, trials.iloc[rows].copy(), rows, qc


def phase_features(trains, events, nbin=4, fixed_window=None):
    """Trial x relative-phase-bin x unit square-root firing rates.

    Each bin is wholly within one trial phase; searchsorted implements [left,right).
    No padding, trial concatenation, smoothing, baseline outside trials, or ITI.
    """
    out = []
    for phase in range(3):
        left, right = events[:, phase], events[:, phase + 1]
        if fixed_window is not None:
            if ((right-left) < fixed_window).any():
                raise ValueError("Fixed neural windows must fit wholly inside each phase.")
            right = left + fixed_window
        edges = left[:, None] + (right-left)[:, None] * np.linspace(0, 1, nbin+1)
        edges[:, -1] = right
        count = np.stack([np.diff(np.searchsorted(s, edges, side="left"), axis=1)
                          for s in trains], axis=-1)
        rate = count / ((right-left)/nbin)[:, None, None]
        out.append(np.sqrt(rate))
    return out


def blocked_splits(rows, nfold=5, purge=1):
    """Contiguous chronological test blocks, with one neighboring retained trial purged."""
    rows = np.asarray(rows)
    positions = np.arange(len(rows))
    for test in np.array_split(positions, nfold):
        lo, hi = max(0, test[0]-purge), min(len(rows), test[-1]+purge+1)
        train = positions[(positions < lo) | (positions >= hi)]
        yield train, test


def fit_probability(x, y, train, test):
    if len(np.unique(y[train])) != 2:
        raise ValueError("A training fold has only one class.")
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight="balanced", solver="liblinear", max_iter=2000,
        random_state=SEED))
    model.fit(x[train], y[train])
    return model.predict_proba(x[test])[:, 1]


def score(y, p):
    if not np.isfinite(p).all() or len(np.unique(y)) != 2:
        raise ValueError("Need finite held-out probabilities and both labels.")
    q = np.clip(np.where(y == 1, p, 1-p), 1e-12, 1.)
    # Balanced-prior log score; a predictive lower bound, not measured neural MI.
    bits = 1 + .5 * (np.log2(q[y == 0]).mean() + np.log2(q[y == 1]).mean())
    return dict(balanced_accuracy=balanced_accuracy_score(y, p >= .5),
                roc_auc=roc_auc_score(y, p), balanced_log_gain_bits=bits)


def nested_decode(features, y, rows):
    """Select temporal representation ONLY in the inner loop; return outer OOF scores."""
    n = len(y)
    pred = {name: np.full(n, np.nan) for name in features}
    pred["nested_selected"] = np.full(n, np.nan)
    selections, fold_ids = [], np.full(n, -1)
    names = list(features)
    for fold, (train, test) in enumerate(blocked_splits(rows)):
        inner = list(blocked_splits(rows[train], 3))
        inner_scores = []
        for name in names:
            prob = np.full(len(train), np.nan)
            for itrain, itest in inner:
                prob[itest] = fit_probability(features[name], y, train[itrain], train[itest])
            inner_scores.append(score(y[train], prob)["balanced_accuracy"])
        best = int(np.argmax(inner_scores))
        for name in names:
            pred[name][test] = fit_probability(features[name], y, train, test)
        pred["nested_selected"][test] = pred[names[best]][test]
        fold_ids[test] = fold
        selections.append(dict(fold=fold, selected=names[best],
                               inner_balanced_accuracy=inner_scores[best],
                               n_train=len(train), n_test=len(test),
                               n_test_A0=int((y[test] == 0).sum()),
                               n_test_A1=int((y[test] == 1).sum())))
    return {name: score(y, p) for name, p in pred.items()}, pred, selections, fold_ids


def reshape_features(phase_arrays, unit_indices):
    result = {name: x[:, :, unit_indices].reshape(len(x), -1)
              for name, x in zip(PHASES, phase_arrays)}
    result["all_phases"] = np.concatenate(list(result.values()), axis=1)
    return result


def summarize(results, out):
    metrics = ("balanced_accuracy", "roc_auc", "balanced_log_gain_bits")
    per_mouse = results.groupby(["variant", "mouse", "brain_area", "representation"],
                               as_index=False)[list(metrics)].mean()
    per_mouse.to_csv(out / "per_mouse.csv", index=False)
    summaries, comparisons = [], []
    for (variant, representation), g in per_mouse.groupby(["variant", "representation"]):
        for metric in metrics:
            wide = g.pivot(index="mouse", columns="brain_area", values=metric).reindex(columns=AREAS).dropna()
            v = wide.to_numpy()
            if len(v) < 2:
                continue
            rng = np.random.default_rng(SEED)
            boot = v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
            for i, area in enumerate(AREAS):
                summaries.append(dict(variant=variant, representation=representation,
                    metric=metric, brain_area=area, n_mice=len(v), estimate=v[:, i].mean(),
                    ci_low=np.quantile(boot[:, i], .025), ci_high=np.quantile(boot[:, i], .975)))
            tests = []
            for i, j in combinations(range(3), 2):
                d = v[:, i]-v[:, j]
                extreme = 0
                for start in range(0, 2**len(v), 4096):
                    bits = np.arange(start, min(start+4096, 2**len(v)), dtype=np.uint64)
                    signs = 2*((bits[:, None] >> np.arange(len(v), dtype=np.uint64)) & 1).astype(float)-1
                    extreme += (np.abs((signs*d).mean(axis=1)) >= abs(d.mean())-1e-12).sum()
                delta = boot[:, i]-boot[:, j]
                tests.append(dict(variant=variant, representation=representation, metric=metric,
                    area_a=AREAS[i], area_b=AREAS[j], n_mice=len(v), difference=d.mean(),
                    ci_low=np.quantile(delta, .025), ci_high=np.quantile(delta, .975),
                    p=float(extreme / 2**len(v)), n_mice_a_higher=int((d > 0).sum())))
            last = 0.
            for rank, k in enumerate(np.argsort([t["p"] for t in tests])):
                last = max(last, min(1., tests[k]["p"]*(len(tests)-rank)))
                tests[k]["p_holm"] = last
            comparisons.extend(tests)
    summary, paired = pd.DataFrame(summaries), pd.DataFrame(comparisons)
    summary.to_csv(out / "area_summary.csv", index=False)
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    return per_mouse, summary, paired


def plot_results(per_mouse, summary, selection, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    primary = per_mouse.query("variant == 'matched' and representation == 'nested_selected'")
    wide = primary.pivot(index="mouse", columns="brain_area", values="balanced_accuracy")
    for _, row in wide.iterrows():
        axes[0].plot(AREAS, row*100, color=".75", lw=.7, alpha=.7)
    s = summary.query("variant == 'matched' and representation == 'nested_selected' and metric == 'balanced_accuracy'").sort_values("brain_area")
    for i, r in enumerate(s.itertuples()):
        axes[0].errorbar(r.brain_area, r.estimate*100,
            yerr=[[100*(r.estimate-r.ci_low)], [100*(r.ci_high-r.estimate)]],
            fmt="o", color=COLORS[i], capsize=5, ms=8)
    axes[0].set(xlabel="Brain area", ylabel="Held-out balanced accuracy (%)",
                title="Primary: matched neurons + nested selection", xticks=AREAS)
    axes[0].axhline(50, color="k", ls="--", lw=1)
    for area, color in zip(AREAS, COLORS):
        g = summary.query("variant == 'matched' and metric == 'balanced_accuracy' and brain_area == @area").set_index("representation").loc[list(CANDIDATES)]
        axes[1].errorbar(range(4), g.estimate*100,
            yerr=np.array([g.estimate-g.ci_low, g.ci_high-g.estimate])*100,
            color=color, marker="o", capsize=3, label=f"Area {area}")
    axes[1].set(xticks=range(4), xticklabels=["Foreperiod", "Stimulus to\noutcome", "Outcome to\nend", "All phases"],
                ylabel="Held-out balanced accuracy (%)", title="Fixed representations (descriptive)")
    axes[1].axhline(50, color="k", ls="--", lw=1)
    axes[1].legend()
    sel = selection.query("variant == 'matched'")
    bottom = np.zeros(3)
    for name, color in zip(CANDIDATES, ("#6c8ebf", "#82b366", "#d6b656", "#9673a6")):
        pct = np.array([100*sel[sel.brain_area == a].selected.eq(name).mean() for a in AREAS])
        axes[2].bar(AREAS, pct, bottom=bottom, label=name, color=color)
        bottom += pct
    axes[2].set(xticks=AREAS, xlabel="Brain area", ylabel="Outer-fold selections (%)",
                title="Temporal choice made inside training data")
    axes[2].legend(fontsize=7)
    fig.savefig(out / "decoding_summary.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    variants = ("matched", "all_units", "phase_mean", "fixed_50ms", "timing_only", "shuffled_labels")
    for i, area in enumerate(AREAS):
        g = summary.query("representation == 'nested_selected' and metric == 'balanced_accuracy' and brain_area == @area").set_index("variant").reindex(variants)
        ax.errorbar(np.arange(len(variants))+(i-1)*.12, g.estimate*100,
            yerr=np.array([g.estimate-g.ci_low, g.ci_high-g.estimate])*100,
            fmt="o", capsize=4, label=f"Area {area}", color=COLORS[i])
    ax.axhline(50, color="k", ls="--", lw=1)
    ax.set(xticks=range(len(variants)), xticklabels=["Matched\nprimary", "All recorded\nneurons", "Phase means\n1 bin/phase", "Fixed 50 ms\nper phase", "Timing only", "Shuffled A\ndiagnostic"],
           ylabel="Held-out balanced accuracy (%)", title="Sensitivity analyses and controls")
    ax.legend()
    fig.savefig(out / "controls.png", dpi=180)
    plt.close(fig)


def report(summary, paired, recording_qc, trial_quality, associations, out):
    s = summary.query("variant == 'matched' and representation == 'nested_selected' and metric == 'balanced_accuracy'").sort_values("estimate", ascending=False)
    top = int(s.iloc[0].brain_area)
    p = paired.query("variant == 'matched' and representation == 'nested_selected' and metric == 'balanced_accuracy'")
    relevant = p[(p.area_a == top) | (p.area_b == top)]
    wins = all((r.difference if r.area_a == top else -r.difference) > 0 and r.p_holm < .05
               for r in relevant.itertuples()) and len(relevant) == 2
    answer = (f"**Brain area {top} contains the most linearly decodable information about variable A under the primary analysis.**"
              if wins else f"**No uniquely superior area is established.** Area {top} has the highest mean primary decoding score, but does not significantly exceed both alternatives.")
    lines = ["# Q11 report: Which brain area contains most information about variable A?", "", answer, "",
        "The analysis excludes inter-trial intervals. The temporal representation is selected in training data; the reported result uses held-out trials. Here, information means cross-validated neural decoding performance, not the total Shannon mutual information in the brain area.", "",
        "## Quantitative answer", "",
        "Primary metric: balanced accuracy, the mean recall for A=0 and A=1; chance is 50%. Mice receive equal weight. Intervals are 95% percentile intervals from 10,000 paired whole-mouse bootstrap samples, conditional on the fitted decoding procedure.", "",
        "| Brain area | Mean | 95% CI | Units | Mice |", "|---|---:|---:|---|---:|"]
    for r in s.sort_values("brain_area").itertuples():
        lines.append(f"| Area {r.brain_area} | {r.estimate*100:.2f} | {r.ci_low*100:.2f} to {r.ci_high*100:.2f} | % balanced accuracy | {r.n_mice} |")
    lines += ["", "Paired area differences (percentage points); exact two-sided sign-flip tests across mice, with Holm correction across the three primary comparisons:", "",
              "| Contrast | Difference | 95% CI | Holm p |", "|---|---:|---:|---:|"]
    for r in p.itertuples():
        lines.append(f"| Area {r.area_a} minus {r.area_b} | {100*r.difference:.2f} | {100*r.ci_low:.2f} to {100*r.ci_high:.2f} | {r.p_holm:.5g} |")
    lines += ["", "Secondary predictive information scores under an artificial balanced class prior (not total neural mutual information):", "",
              "| Brain area | Mean log-score gain | 95% CI | Units |", "|---|---:|---:|---|"]
    info = summary.query("variant == 'matched' and representation == 'nested_selected' and metric == 'balanced_log_gain_bits'").sort_values("brain_area")
    for r in info.itertuples():
        lines.append(f"| Area {r.brain_area} | {r.estimate:.3f} | {r.ci_low:.3f} to {r.ci_high:.3f} | bits per trial, balanced prior |")
    lines += ["", "The mean ordering depends on the scoring rule: log-score gain depends on probabilistic calibration as well as separability. This is another reason not to equate the highest balanced-accuracy estimate with a definitive ranking of total neural information."]
    lines += ["", "## Data and exclusions", "",
        f"Read {recording_qc.mouse.nunique()} numeric recording folders (one recording per mouse, following the existing repository convention). Retained {int(recording_qc.n_trials.sum())} of {len(trial_quality)} trial rows. Area IDs 1-3 are anonymized; anatomical names are unavailable.", "",
        "All four event times must be finite and strictly increasing. Trials must have binary A, unique trial/stimulus starts, lie inside the observed spike span, end no later than the next trial starts, and have no phase longer than 30 seconds. The duration cap is a conservative, label-independent protection against malformed timestamps and changes the analyzed population. No clock shifts or timestamp repairs are invented. Full exclusion reasons and source row numbers are exported.", ""]
    for reason, count in trial_quality.status.value_counts().items():
        lines.append(f"- {reason}: {count}")
    lines += ["", f"The retained A=0 fraction ranges from {recording_qc.fraction_A0.min()*100:.1f}% to {recording_qc.fraction_A0.max()*100:.1f}% across mice. Ordinary accuracy would be misleading. The matched analysis uses {recording_qc.n_matched.min()}-{recording_qc.n_matched.max()} neurons per area in each mouse, the smallest area population in that recording; five seeded subsets are averaged. Units are selected without using A; silent neurons remain and training scaling handles constant features.", "",
        "## Analysis", "",
        "1. Divide each valid trial into trial start to stimulus (foreperiod), stimulus to outcome, and outcome to trial end. Subdivide each phase into four equal relative-time bins. Count spikes in half-open [left,right) bins, divide by exact bin duration, and take square roots of firing rates. Each spike used belongs to a valid trial. No ITI samples, padding, smoothing or adjacent-trial concatenation enter the features.",
        "2. Candidate representations are each of the three phases separately and their concatenation (all phases). This covers the entire valid trial and permits information distributed across phases. It does not exhaust every possible sliding window or nonlinear temporal code.",
        "3. Fit a training-standardized linear logistic decoder (C=0.1, balanced class weights). Five chronological outer test blocks are shared across areas. Remove the immediately neighboring retained trial on either side of each held-out block from training. This is blocked interpolation across the recording, not a forecast into a new session.",
        "4. Inside each outer training set, use three chronological validation blocks with the same neighbor purge to select the representation with highest pooled inner held-out balanced accuracy. Select separately per mouse, area and subset. Refit on outer training trials and predict the untouched outer block. No test labels select the phase, features, scaling, threshold or hyperparameters. C=0.1 and probability threshold 0.5 are fixed in advance.",
        "5. Compute each subset's balanced accuracy from all outer held-out predictions; average five subset scores within mouse/area, then average mice. Subsets, folds and neurons are not independent statistical replicates. Exact paired sign-flip tests assume exchangeable area labels (or symmetric paired differences) under the null. Bootstrap intervals use mice as independent sampling units.", "",
        "The phase-specific scores and selection frequencies are descriptive. Taking the maximum of those outer scores would reintroduce selection bias; it is not the primary estimator. The only confirmatory family is the three primary balanced-accuracy area contrasts. Other tables are sensitivity analyses.", "",
        "## Sensitivity analyses and controls", "",
        "| Analysis | Area 1 | Area 2 | Area 3 |", "|---|---:|---:|---:|"]
    for variant, label in [("matched", "Matched neurons, nested selection"), ("all_units", "All recorded neurons"),
                            ("phase_mean", "One firing-rate bin per phase"), ("fixed_50ms", "Fixed first 50 ms of each phase"), ("timing_only", "Phase durations only"),
                            ("shuffled_labels", "One shuffled-label diagnostic")]:
        g = summary.query("variant == @variant and representation == 'nested_selected' and metric == 'balanced_accuracy'").set_index("brain_area")
        lines.append("| " + label + " | " + " | ".join(f"{100*g.loc[a,'estimate']:.2f}%" for a in AREAS) + " |")
    fixed_qc = pd.read_csv(out / "fixed_window_qc.csv")
    lines += ["", "The all-neuron analysis measures information available in the recorded population and is affected by unequal sampling. The phase-mean analysis checks dependence on within-phase temporal resolution (three matched subsets). Timing-only models use log phase duration with the same nested procedure and are identical across areas. Duration is excluded as an explicit neural feature, but rate estimation and time warping still depend on it. Timing decoding is therefore a confound diagnostic, not a subtraction or estimate of unique neural information.", "",
        f"**Timing is a major interpretive limitation:** durations alone decode A at nearly 100%. Consequently, variable-duration neural decoding cannot establish information unique to neural activity beyond trial timing. The fixed-exposure check uses only the first 50 ms of each phase, in four fixed 12.5-ms bins, with three matched subsets and the same nested temporal choice. It retains {fixed_qc.n_fixed_trials.sum()} trials after additionally excluding {fixed_qc.n_short_trials.sum()} trials with a phase shorter than 50 ms. This removes variable exposure from those features, but samples only a short part of each phase and cannot rule out neural information later in the trial. The control was added after inspecting the timing result and is exploratory.", "",
        "One independently shuffled A sequence per mouse is run through the complete nested procedure on one matched subset, with identical shuffled labels across areas. This is a pipeline sanity check, not a permutation significance test or an exhaustive null distribution. Its uncertainty is across mice. No above-chance p-value is claimed from this single shuffle.", "",
        "Secondary ROC AUC and balanced-prior predictive log gain are exported. Log gain equals 1 plus the mean class-balanced log2 probability of the correct label; zero corresponds to an uninformative 0.5 prediction and negative values are possible for poor probabilities. It is an out-of-sample variational lower-bound estimate for a balanced-prior decoding problem, not a plug-in estimate of the full neural mutual information under the observed class prior.", "",
        "## Interpretation and limits", "",
        "The conclusion is specific to spike-based linear decoding, the sampled neurons, the retained trials, and this temporal search. No LFP analysis or causal claim is made. A more powerful nonlinear model or finer temporal search could produce a different ordering. Paired mouse bootstrap intervals do not include all within-recording fitting or neuron-sampling uncertainty; five subset repeats only reduce sampling variability. Temporal blocking and a one-trial purge reduce nearby-trial leakage but do not remove long-range drift or behavior confounds.", "",
        f"The mean majority-label prediction of A from B alone is {100*associations.B_predicts_A.mean():.1f}% across mice, and from C alone is {100*associations.C_predicts_A.mean():.1f}% (descriptive in-sample association, not validated decoding). See label_associations.csv for contingencies. Information about A can reflect stimulus, action, outcome, timing, or another correlated variable; this analysis does not isolate A uniquely after conditioning on B, C and behavior.", "",
        "The strongest area may exploit different phases in different mice. All-phase concatenation is available as a candidate to avoid forcing a single short segment. The exact identity of variable A and anatomical names cannot be inferred from the anonymized files.", "",
        "## Reproduction and outputs", "",
        "Run `python q11_analysis.py` and `python build_q11_notebook.py` from the repository root. Set `--data` or `--out` on the analysis script to use another dataset/output path. Q11.ipynb displays the computed results and can recompute them with RECOMPUTE=True. Raw files and previous-question results are read only. input_manifest.csv records SHA-256 hashes; configuration.json records software and analysis settings. trial_qc.csv, recording_qc.csv, fixed_window_qc.csv, fixed_window_trials.csv, subset_units.csv, fold_selections.csv, held_out_predictions.csv, repeat_scores.csv, per_mouse.csv, area_summary.csv and paired_comparisons.csv support audit and reuse.", "",
        "![Primary decoding and temporal selection](decoding_summary.png)", "", "![Sensitivity analyses and controls](controls.png)", "",
        "## Method references", "",
        "- [scikit-learn: nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).",
        "- [scikit-learn: balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html).", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def fixed_duration_control(data, out):
    """Exploratory constant-exposure control prompted by nearly perfect timing decoding."""
    scores, selection, subsets, quality, trial_rows = [], [], [], [], []
    with threadpool_limits(limits=1):
        for folder in discover(data):
            mouse = int(folder.name)
            ids, areas, trains, trials, rows, _ = load_recording(folder)
            events = trials[list(EVENTS)].to_numpy(float)
            keep = (np.diff(events, axis=1) >= .05).all(axis=1)
            y, rows = trials.variable_A.to_numpy(int)[keep], rows[keep]
            quality.append(dict(mouse=mouse, n_fixed_trials=int(keep.sum()), n_short_trials=int((~keep).sum())))
            trial_rows.extend(dict(mouse=mouse, trial_row=int(row), included=bool(k))
                              for row, k in zip(trials.index, keep))
            phase = phase_features(trains, events[keep], 4, fixed_window=.05)
            nmatch = min(int((areas == a).sum()) for a in AREAS)
            for area in AREAS:
                available = np.flatnonzero(areas == area)
                for repeat in range(3):
                    rng = np.random.default_rng(SEED+mouse*1000+area*100+repeat)
                    chosen = np.sort(rng.choice(available, nmatch, replace=False))
                    decoded, _, selected, _ = nested_decode(reshape_features(phase, chosen), y, rows)
                    common = dict(mouse=mouse, brain_area=area, variant="fixed_50ms", repeat=repeat)
                    scores.extend(dict(**common, representation=name, n_units=len(chosen), **values)
                                  for name, values in decoded.items())
                    selection.extend(dict(**common, **s) for s in selected)
                    subsets.extend(dict(**common, cluster_id=int(ids[j])) for j in chosen)
            print(f"Fixed-exposure control: mouse {mouse}, {len(y)} trials", flush=True)
    for name, values in (("repeat_scores", scores), ("fold_selections", selection), ("subset_units", subsets)):
        original = pd.read_csv(out / f"{name}.csv")
        merged = pd.concat([original[original.variant != "fixed_50ms"], pd.DataFrame(values)], ignore_index=True)
        merged.to_csv(out / f"{name}.csv", index=False)
    pd.DataFrame(quality).to_csv(out / "fixed_window_qc.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(out / "fixed_window_trials.csv", index=False)


def finalize(out):
    results = pd.read_csv(out / "repeat_scores.csv")
    selection = pd.read_csv(out / "fold_selections.csv")
    rq, tq = pd.read_csv(out / "recording_qc.csv"), pd.read_csv(out / "trial_qc.csv")
    association = pd.read_csv(out / "label_associations.csv")
    per_mouse, summary, paired = summarize(results, out)
    plot_results(per_mouse, summary, selection, out)
    report(summary, paired, rq, tq, association, out)
    return summary


def main(data=DATA, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores, selections, predictions, quality, recording_quality, manifest, subsets, associations = ([] for _ in range(8))
    start_time = time.perf_counter()
    with threadpool_limits(limits=1):
        for folder in discover(data):
            mouse = int(folder.name)
            ids, areas, trains, trials, rows, qc = load_recording(folder)
            y = trials.variable_A.to_numpy(int)
            if len(y) < 100 or min(np.bincount(y, minlength=2)) < 15:
                raise ValueError(f"Mouse {mouse}: insufficient trials or minority labels")
            nmatch = min(int((areas == a).sum()) for a in AREAS)
            if nmatch < 2:
                raise ValueError(f"Mouse {mouse}: fewer than two neurons in an area")
            qc["mouse"] = mouse
            quality.extend(qc.to_dict("records"))
            recording_quality.append(dict(mouse=mouse, n_trials=len(y), n_original=len(qc),
                n_A0=int((y == 0).sum()), n_A1=int((y == 1).sum()), fraction_A0=float((y == 0).mean()),
                n_matched=nmatch, **{f"n_units_area_{a}": int((areas == a).sum()) for a in AREAS}))
            association = dict(mouse=mouse)
            for variable in ("B", "C"):
                tab = pd.crosstab(trials[f"variable_{variable}"], y)
                association[f"{variable}_predicts_A"] = tab.max(axis=1).sum()/len(y)
                association[f"{variable}_contingency"] = tab.to_json()
            associations.append(association)
            for name in ("spikes.npy", "clusters.npy", "brain_area.npy", "trial_data.csv"):
                file = folder / name
                manifest.append(dict(mouse=mouse, file=str(file), bytes=file.stat().st_size,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            events = trials[list(EVENTS)].to_numpy(float)
            four = phase_features(trains, events, 4)
            one = phase_features(trains, events, 1)
            shuffled = np.random.default_rng(SEED+mouse+9000).permutation(y)
            timing = {name: np.log(np.diff(events, axis=1)[:, i:i+1]) for i, name in enumerate(PHASES)}
            timing["all_phases"] = np.log(np.diff(events, axis=1))
            timing_result = nested_decode(timing, y, rows)
            for area in AREAS:
                available = np.flatnonzero(areas == area)
                for variant, repeats in (("matched", 5), ("all_units", 1), ("phase_mean", 3), ("shuffled_labels", 1), ("timing_only", 1)):
                    for repeat in range(repeats):
                        rng = np.random.default_rng(SEED + mouse*1000 + area*100 + repeat)
                        chosen = available if variant == "all_units" else np.sort(rng.choice(available, nmatch, replace=False))
                        truth = shuffled if variant == "shuffled_labels" else y
                        if variant == "timing_only":
                            decoded, probs, chosen_phases, fold_ids = timing_result
                        else:
                            features = reshape_features(one if variant == "phase_mean" else four, chosen)
                            decoded, probs, chosen_phases, fold_ids = nested_decode(features, truth, rows)
                            subsets.extend(dict(mouse=mouse, brain_area=area, variant=variant,
                                repeat=repeat, cluster_id=int(ids[j])) for j in chosen)
                        common = dict(mouse=mouse, brain_area=area, variant=variant, repeat=repeat)
                        scores.extend(dict(**common, representation=name, n_units=0 if variant == "timing_only" else len(chosen), **values)
                                      for name, values in decoded.items())
                        selections.extend(dict(**common, **s) for s in chosen_phases)
                        # Export the primary OOF predictions; all fixed-representation scores remain in repeat_scores.
                        if variant in ("matched", "shuffled_labels", "timing_only"):
                            predictions.extend(dict(**common, trial_row=int(row), fold=int(fold),
                                variable_A=int(label), probability_A1=float(prob)) for row, fold, label, prob
                                in zip(rows, fold_ids, truth, probs["nested_selected"]))
            print(f"Mouse {mouse:2d}: {len(y)} trials, {nmatch} matched neurons/area; {time.perf_counter()-start_time:.1f}s", flush=True)
    results, selection = pd.DataFrame(scores), pd.DataFrame(selections)
    tq, rq, association = pd.DataFrame(quality), pd.DataFrame(recording_quality), pd.DataFrame(associations)
    for filename, frame in [("repeat_scores", results), ("fold_selections", selection),
                            ("held_out_predictions", pd.DataFrame(predictions)), ("trial_qc", tq),
                            ("recording_qc", rq), ("input_manifest", pd.DataFrame(manifest)),
                            ("subset_units", pd.DataFrame(subsets)), ("label_associations", association)]:
        frame.to_csv(out / f"{filename}.csv", index=False)
    fixed_duration_control(data, out)
    summary = finalize(out)
    config = dict(seed=SEED, data=str(data), n_outer_folds=5, n_inner_folds=3,
        purge_neighbor_trials=1, matched_repeats=5, phase_bins=4, max_phase_seconds=30,
        logistic_C=.1, bootstrap_samples=10000, candidates=CANDIDATES,
        exploratory_fixed_window_seconds=.05, fixed_window_repeats=3,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__),
        elapsed_seconds=time.perf_counter()-start_time)
    (out / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8").split("## Data and exclusions")[0], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.data, args.out)
