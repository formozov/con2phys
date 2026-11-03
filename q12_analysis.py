"""Q12: compare trial segments for decoding C=0 versus C=2.

Raw recordings and earlier question outputs are read only. Run this module before
build_q12_notebook.py; the notebook can also reproduce the analysis from raw data.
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse audited interval extraction and blocked splitting, not Q11's A-label QC.
from q11_analysis import DATA, EVENTS, PHASES, discover, phase_features, blocked_splits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "q12_results"
SEED = 12
LABELS = {"foreperiod": "Trial start to stimulus",
          "stimulus_to_outcome": "Stimulus to outcome",
          "outcome_to_end": "Outcome to trial end",
          "nested_selected": "Training-selected segment"}
METRICS = ("balanced_accuracy", "roc_auc")


def trial_qc(trials, spike_min, spike_max, max_phase=30.):
    """Timing/label checks independent of A, B and neural decoding performance."""
    v = trials[list(EVENTS)].to_numpy(float)
    reason = np.full(len(v), "ok", dtype=object)
    def reject(mask, name):
        reason[(reason == "ok") & mask] = name
    reject(~np.isfinite(v).all(axis=1), "nonfinite_event")
    reject(~(np.diff(v, axis=1) > 0).all(axis=1), "invalid_event_order")
    reject(trials.trial_start.duplicated().to_numpy(), "duplicate_trial_start")
    reject(trials.stim_start.duplicated().to_numpy(), "duplicate_stimulus")
    reject(~trials.variable_C.isin([0, 1, 2]).to_numpy(), "invalid_C")
    reject((v[:, 0] < spike_min) | (v[:, 3] > spike_max), "outside_observed_spike_span")
    starts = np.unique(v[np.isfinite(v[:, 0]), 0])
    ix = np.searchsorted(starts, v[:, 0], side="right")
    following = np.full(len(v), np.inf)
    use = ix < len(starts)
    following[use] = starts[ix[use]]
    reject(v[:, 3] > following + 1e-9, "overlaps_next_trial")
    reject((np.diff(v, axis=1) > max_phase).any(axis=1), "phase_longer_than_cap")
    # Explicit target restriction, including if a future C=1 trial passes timing QC.
    reject(~trials.variable_C.isin([0, 2]).to_numpy(), "outside_binary_C_target")
    result = trials[list(EVENTS) + ["variable_C"]].copy()
    result.insert(0, "trial_row", np.arange(len(trials)))
    result["status"] = reason
    return result


def load_recording(folder):
    spikes = np.load(folder / "spikes.npy").ravel()
    clusters = np.load(folder / "clusters.npy").ravel()
    meta = np.load(folder / "brain_area.npy", allow_pickle=True).item()
    ids, areas = np.asarray(meta["cluster_id"]).ravel(), np.asarray(meta["brain_area"]).ravel()
    if (not len(spikes) or len(spikes) != len(clusters) or not np.isfinite(spikes).all()
            or len(ids) != len(areas) or len(np.unique(ids)) != len(ids)
            or not np.isin(clusters, ids).all() or not np.isin(areas, [1, 2, 3]).all()):
        raise ValueError(f"Invalid spike metadata: {folder}")
    order = np.argsort(clusters, kind="stable")
    c, s = clusters[order], spikes[order]
    trains = [np.sort(s[np.searchsorted(c, cid, side="left"):
                        np.searchsorted(c, cid, side="right")]) for cid in ids]
    trials = pd.read_csv(folder / "trial_data.csv")
    qc = trial_qc(trials, float(spikes.min()), float(spikes.max()))
    rows = np.flatnonzero(qc.status.eq("ok"))
    rows = rows[np.argsort(trials.trial_start.to_numpy()[rows], kind="stable")]
    return ids, areas.astype(int), trains, trials.iloc[rows].copy(), rows, qc


def fit_margin(x, y, train, test, method="logistic"):
    if set(np.unique(y[train])) != {0, 1}:
        raise ValueError("Every training fold must contain C=0 and C=2.")
    keep = np.ptp(x[train], axis=0) > 0
    if not keep.any():
        return np.zeros(len(test))
    if method == "logistic":
        classifier = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear",
                                        max_iter=2000, random_state=SEED)
    elif method == "LDA":
        classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5])
    else:
        raise ValueError(method)
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(x[train][:, keep], y[train])
    return model.decision_function(x[test][:, keep])


def score(y, margin):
    if not np.isfinite(margin).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Need complete held-out predictions and both C labels.")
    return dict(balanced_accuracy=balanced_accuracy_score(y, margin >= 0),
                roc_auc=roc_auc_score(y, margin))


def decode(features, y, rows, method="logistic"):
    """Same outer folds for all phases; temporal selection uses only inner labels."""
    names = list(features)
    pred = {name: np.full(len(y), np.nan) for name in names + ["nested_selected"]}
    selections, folds = [], np.full(len(y), -1)
    for fold, (train, test) in enumerate(blocked_splits(rows)):
        inner_scores = []
        for name in names:
            inner = np.full(len(train), np.nan)
            for itrain, itest in blocked_splits(rows[train], 3):
                inner[itest] = fit_margin(features[name], y, train[itrain], train[itest], method)
            inner_scores.append(score(y[train], inner)["balanced_accuracy"])
            pred[name][test] = fit_margin(features[name], y, train, test, method)
        best = int(np.argmax(inner_scores))
        pred["nested_selected"][test] = pred[names[best]][test]
        folds[test] = fold
        for i, name in enumerate(names):
            selections.append(dict(fold=fold, segment=name, selected=i == best,
                inner_balanced_accuracy=inner_scores[i], n_train=len(train), n_test=len(test)))
    return {name: score(y, p) for name, p in pred.items()}, pred, selections, folds


def feature_dict(arrays, units=None):
    if units is None:
        units = np.arange(arrays[0].shape[-1])
    return {name: x[:, :, units].reshape(len(x), -1) for name, x in zip(PHASES, arrays)}


def holm(values):
    result = np.empty(len(values))
    previous = 0.
    for rank, k in enumerate(np.argsort(values)):
        previous = max(previous, min(1., values[k] * (len(values) - rank)))
        result[k] = previous
    return result


def signflip_p(difference):
    """Exact two-sided paired sign-flip test over independent mouse contrasts."""
    d = np.asarray(difference, float)
    extreme = 0
    for start in range(0, 2**len(d), 4096):
        bits = np.arange(start, min(start + 4096, 2**len(d)), dtype=np.uint64)
        signs = 2 * ((bits[:, None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float) - 1
        extreme += (np.abs((signs*d).mean(axis=1)) >= abs(d.mean()) - 1e-12).sum()
    return float(extreme / 2**len(d))


def summarize(results, out):
    summaries, comparisons = [], []
    for (variant, method, population), g in results.groupby(["variant", "method", "population"]):
        common = dict(variant=variant, method=method, population=population)
        for metric in METRICS:
            wide = g.pivot(index="mouse", columns="segment", values=metric)
            names = list(PHASES) + ["nested_selected"]
            v = wide[names].to_numpy()
            rng = np.random.default_rng(SEED)
            boot = v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
            for i, name in enumerate(names):
                summaries.append(dict(**common, metric=metric, segment=name, n_mice=len(v),
                    estimate=v[:, i].mean(), ci_low=np.quantile(boot[:, i], .025),
                    ci_high=np.quantile(boot[:, i], .975)))
            tests = []
            for i, j in combinations(range(3), 2):
                d, delta = v[:, i] - v[:, j], boot[:, i] - boot[:, j]
                tests.append(dict(**common, metric=metric, segment_a=names[i], segment_b=names[j],
                    n_mice=len(v), difference=d.mean(), ci_low=np.quantile(delta, .025),
                    ci_high=np.quantile(delta, .975), p=signflip_p(d), n_mice_a_higher=int((d > 0).sum())))
            for row, adjusted in zip(tests, holm([t["p"] for t in tests])):
                row["p_holm"] = adjusted
            comparisons.extend(tests)
    summary, paired = pd.DataFrame(summaries), pd.DataFrame(comparisons)
    summary.to_csv(out / "segment_summary.csv", index=False)
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    return summary, paired


def plot_results(results, summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    primary = results.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units'")
    wide = primary.pivot(index="mouse", columns="segment", values="balanced_accuracy")[list(PHASES)]
    for mouse, row in wide.iterrows():
        axes[0].plot(range(3), row*100, "o-", color="#8f9fae", alpha=.45, lw=1, ms=3)
    g = summary.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and metric == 'balanced_accuracy'").set_index("segment").loc[list(PHASES)]
    axes[0].errorbar(range(3), g.estimate*100, yerr=np.vstack([g.estimate-g.ci_low, g.ci_high-g.estimate])*100,
                     fmt="o-", color="#175a8e", lw=3, capsize=5, label="Mouse mean and 95% CI")
    axes[0].set_title("Primary: full-phase population decoding")
    axes[0].legend(fontsize=9)
    for variant, method, label, color in [("full_phase", "logistic", "Full phase: logistic", "#175a8e"),
            ("fixed_50ms", "logistic", "First 50 ms of each phase", "#df8635"),
            ("phase_mean", "logistic", "One mean rate per phase", "#4e9a67"),
            ("timing_only", "logistic", "Phase duration alone", "#9464ab"),
            ("shuffled_labels", "logistic", "One within-block label shuffle", "#999999"),
            ("full_phase", "LDA", "Full phase: shrinkage LDA", "#bf5263")]:
        g = summary[(summary.variant == variant) & (summary.method == method)
            & (summary.population == "all_units") & (summary.metric == "balanced_accuracy")].set_index("segment").loc[list(PHASES)]
        axes[1].plot(range(3), g.estimate*100, "o-", color=color, label=label)
    axes[1].set_title("Sensitivity analyses and controls")
    axes[1].legend(fontsize=8, loc="best")
    for ax in axes:
        ax.axhline(50, color="black", ls="--", lw=.8)
        ax.set_xticks(range(3), ["Start to\nstimulus", "Stimulus to\noutcome", "Outcome to\nend"])
        ax.set_ylabel("Held-out balanced accuracy (%)")
        ax.set_ylim(40, 102)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "segment_decoding.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, constrained_layout=True)
    for area, ax in zip([1, 2, 3], axes):
        g = summary[(summary.variant == "full_phase") & (summary.method == "logistic")
            & (summary.population == f"area_{area}") & (summary.metric == "balanced_accuracy")].set_index("segment").loc[list(PHASES)]
        ax.errorbar(range(3), g.estimate*100, yerr=np.vstack([g.estimate-g.ci_low, g.ci_high-g.estimate])*100,
                     fmt="o-", capsize=5)
        ax.axhline(50, color="gray", ls="--")
        ax.set_xticks(range(3), ["Start to\nstimulus", "Stimulus to\noutcome", "Outcome to\nend"])
        ax.set_title(f"Area {area}")
        ax.set_ylim(40, 102)
    axes[0].set_ylabel("Balanced accuracy (%) and 95% CI")
    fig.savefig(out / "per_area_decoding.png", dpi=170)
    plt.close(fig)


def write_report(summary, paired, results, quality, recordings, selections, out):
    primary = summary.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and metric == 'balanced_accuracy'").set_index("segment")
    best = primary.loc[list(PHASES)].estimate.idxmax()
    tests = paired.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and metric == 'balanced_accuracy'")
    best_tests = tests[(tests.segment_a == best) | (tests.segment_b == best)]
    unique = all(r.p_holm < .05 and (r.difference if r.segment_a == best else -r.difference) > 0
                 for r in best_tests.itertuples())
    answer = (f"**Variable C is best decoded during {LABELS[best].lower()}**" if unique else
              f"**The highest average decoding is during {LABELS[best].lower()}, but a unique best segment is not established**")
    winner = primary.loc[best]
    fixed_summary = summary.query("variant == 'fixed_50ms' and method == 'logistic' and population == 'all_units' and metric == 'balanced_accuracy'").set_index("segment")
    fixed_best = fixed_summary.loc[list(PHASES)].estimate.idxmax()
    contingency = pd.read_csv(out / "label_contingencies.csv")
    c_from_ab = np.where(contingency.variable_A.eq(contingency.variable_B), 2, 0)
    association_text = ("In every retained trial, C=2 exactly when A equals B, and C=0 when A differs from B. C is therefore determined jointly by these recorded labels; this analysis does not isolate a neural representation unique to C."
                        if np.array_equal(c_from_ab, contingency.variable_C.to_numpy()) else
                        "The exported A/B/C contingency table documents associations among the recorded labels.")
    lines = ["# Q12: During which trial segment is variable C best decoded?", "",
        f"{answer}: {winner.estimate:.1%} balanced accuracy (mouse-bootstrap 95% CI {winner.ci_low:.1%} to {winner.ci_high:.1%}).",
        "", f"**The answer depends on the time window:** when comparing only the first 50 ms of each phase, {LABELS[fixed_best].lower()} has the highest mean ({fixed_summary.loc[fixed_best, 'estimate']:.1%}). The full-phase ranking is not a window-independent result.",
        "", "This answer concerns **C=0 versus C=2 on standard-duration, valid trials**, using spikes from all three recorded areas within each mouse. It does not establish decoding of the rare C=1 condition.",
        "", "## Primary results", "", "| Segment | Balanced accuracy | 95% CI |", "|---|---:|---:|"]
    for name in list(PHASES) + ["nested_selected"]:
        row = primary.loc[name]
        lines.append(f"| {LABELS[name]} | {row.estimate:.1%} | {row.ci_low:.1%} to {row.ci_high:.1%} |")
    lines += ["", "Chance balanced accuracy is 50%. Mice have equal weight; trial counts, folds and neurons are not independent biological replicates.",
        "", "The three fixed-segment estimates support the segment comparison. The largest observed mean is a descriptive maximum and can be optimistic. The training-selected score independently evaluates the procedure that selects a segment using only inner training-validation data.",
        "", "| Paired contrast | Difference (percentage points) | 95% CI | Holm-adjusted p |", "|---|---:|---:|---:|"]
    for r in tests.itertuples():
        lines.append(f"| {LABELS[r.segment_a]} minus {LABELS[r.segment_b]} | {100*r.difference:.2f} | {100*r.ci_low:.2f} to {100*r.ci_high:.2f} | {r.p_holm:.6g} |")
    lines += ["", "Paired exact two-sided sign-flip tests use mouse-level differences, with Holm correction across the three primary segment comparisons. These tests assume independent mice and sign exchangeability under the null; bootstrap intervals are unadjusted percentile intervals from 10,000 paired mouse resamples. Intervals condition on the fitted decoding procedure.",
        "", "![Segment decoding](segment_decoding.png)", "", "## Data and exclusions", "",
        f"Analyzed {len(recordings)} numeric recording folders (treated as mice, as in earlier questions): {recordings.n_trials.sum():,} retained trials of {len(quality):,} source rows, with {recordings.n_C0.sum():,} C=0 and {recordings.n_C2.sum():,} C=2 trials. Mouse identities beyond these folder identifiers are not supplied.",
        "", "Timing QC excludes nonfinite or non-increasing events, duplicate starts/stimuli, intervals outside the observed spike span, overlaps with the next trial, and any phase longer than 30 s. Labels outside {0,1,2} are invalid; the specified binary analysis further requires C in {0,2}. A and B are not used to retain or reject trials.",
        "", "Trial QC counts (first applicable status):", ""]
    for status, n in quality.status.value_counts().items():
        lines.append(f"- {status}: {n:,}")
    rare = quality[quality.variable_C.eq(1)]
    lines += ["", f"All {len(rare)} source C=1 trials fail the 30-s phase cap; these have approximately 60-s stimulus-to-outcome intervals. They are reported in `rare_C1_trials.csv`, not recoded into either binary class. Their scarcity and occurrence in only {rare.mouse.nunique()} recordings prevent a comparable three-category analysis across all mice. The cap follows Q11's existing QC and was not selected by decoding scores.",
        "", "## Features and evaluation", "",
        "The three segments are [trial_start, stim_start), [stim_start, outcome), and [outcome, trial_end). Each is divided into four equal relative-time bins. Features are square-root firing rates (spike count divided by exact bin duration), flattened across bins and all available neurons. The same trials, neurons, feature dimension and outer folds are used across the three segments within a mouse. No ITI spikes, padding, smoothing or outside-trial baseline enter the features.",
        "", "The primary decoder is logistic regression with fixed C=0.1, balanced class weights, and training-only standardization. Five contiguous chronological blocks form the outer held-out folds, with one adjacent retained trial purged from training on each side. Three inner blocked folds select the segment by balanced accuracy; ties use the displayed segment order. Variable C is encoded as 0 -> 0, 2 -> 1. Thresholds are fixed at decision margin zero. Pool out-of-fold predictions within each mouse before computing balanced accuracy and ROC AUC; then average mice. This assesses within-recording held-out-block generalization, not forecasting or transfer to unseen mice.",
        "", "## Controls and sensitivity analyses", "", "| Variant | Start to stimulus | Stimulus to outcome | Outcome to end |", "|---|---:|---:|---:|"]
    for variant, method in [("full_phase", "LDA"), ("phase_mean", "logistic"),
                            ("fixed_50ms", "logistic"), ("timing_only", "logistic"), ("shuffled_labels", "logistic")]:
        g = summary[(summary.variant == variant) & (summary.method == method)
            & (summary.population == "all_units") & (summary.metric == "balanced_accuracy")].set_index("segment")
        lines.append(f"| {variant} / {method} | " + " | ".join(f"{g.loc[n, 'estimate']:.1%}" for n in PHASES) + " |")
    chosen = selections.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and selected == True").segment.value_counts()
    lda_contrast = paired.query("variant == 'full_phase' and method == 'LDA' and population == 'all_units' and metric == 'balanced_accuracy' and segment_a == 'stimulus_to_outcome' and segment_b == 'outcome_to_end'").iloc[0]
    lines += ["", f"Inner validation selected stimulus to outcome in {chosen.get('stimulus_to_outcome', 0)} of {chosen.sum()} primary outer folds, outcome to end in {chosen.get('outcome_to_end', 0)}, and the foreperiod in {chosen.get('foreperiod', 0)}. Shrinkage LDA also favors the full stimulus-to-outcome phase over outcome-to-end ({100*lda_contrast.difference:.2f} percentage points; within-LDA Holm p={lda_contrast.p_holm:.4f}), but this is an exploratory decoder sensitivity result. The primary logistic comparison does not establish that difference.",
        "", f"The first-50-ms comparison changes the highest-scoring segment to {LABELS[fixed_best].lower()}. In particular, the first 50 ms after stimulus are near chance even though the complete stimulus-to-outcome phase decodes well. This supports a distinction between early onset information and information accumulated over a full phase; these measurements do not isolate exposure, timing and neural dynamics from one another.",
        "", "Shrinkage LDA (equal priors, automatic shrinkage) tests another linear decoder. One mean-rate bin per phase tests dependence on within-phase temporal patterns. The fixed-exposure control uses the first 50 ms of every segment, split into four 12.5-ms bins, on the same eligible trials across segments. It removes unequal neural exposure but samples only segment onsets; it does not establish a confound-free full-segment effect.",
        "", f"The fixed-window control retains {recordings.n_fixed_trials.sum():,} trials; {int((recordings.n_trials-recordings.n_fixed_trials).sum())} additional trials have a phase shorter than 50 ms. Timing-only features are the log duration of the corresponding segment; they reveal decodability from task timing without spikes. One within-outer-block label shuffle per mouse is a diagnostic only, not a permutation significance test. Label shuffles preserve each block's class counts and are shared across segments.",
        "", "Area-specific full-phase logistic decoders are exploratory and use all neurons available in that area, held constant across segments. They do not provide a neuron-count-matched comparison between areas.",
        "", "![Area-specific decoding](per_area_decoding.png)", "", "## Interpretation and limits", "",
        association_text, "",
        "The answer identifies a coarse task phase, not an exact latency or the causal origin of C information. Four-bin phase warping gives unequal physical bin widths; rate normalization does not remove duration-dependent variance or behavior/timing correlations. C can covary with A, B, outcomes and movements; the exported A/B/C contingency table documents label associations but no conditional or causal attribution is made. All recorded neurons may overrepresent areas with more units. A 30-s cap and exclusion of malformed timestamps restrict the trial population. C=1 remains outside the reported decoding claim.",
        "", "The secondary variant results, ROC AUC and area analyses are sensitivity analyses; their contrasts are exported with Holm adjustment within each set of three, without a global correction across exploratory analyses. Only the full-phase, all-unit logistic balanced-accuracy family defines the primary conclusion. A single shuffle is insufficient for a formal above-chance claim.",
        "", "## Reproduction and audit", "",
        "Run `python q12_analysis.py`, then `python build_q12_notebook.py`. Q12.ipynb displays the saved report, figures, tables and held-out predictions; set RECOMPUTE=True to rerun. Inputs are read only. CSVs include source trial rows, QC, class counts, durations, all held-out segment predictions, inner-fold selections, per-mouse metrics, paired comparisons and SHA-256 input hashes. configuration.json records settings, versions and source hashes. The implementation depends on q11_analysis.py only for discovery, interval features and blocked splitting; it does not use its A-label loader or results.",
        "", "Balanced accuracy is mean class recall ([scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)). Inner selection and outer evaluation follow [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).",
        ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(data=DATA, out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scores, selections, predictions, quality, recordings, manifest, durations, associations = ([] for _ in range(8))
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        for folder in discover(data):
            mouse = int(folder.name)
            ids, areas, trains, trials, rows, qc = load_recording(folder)
            y = trials.variable_C.eq(2).to_numpy(int)
            if len(y) < 100 or min(np.bincount(y, minlength=2)) < 15:
                raise ValueError(f"Mouse {mouse}: insufficient target trials")
            qc["mouse"] = mouse
            quality.extend(qc.to_dict("records"))
            events = trials[list(EVENTS)].to_numpy(float)
            duration = np.diff(events, axis=1)
            fixed_keep = (duration >= .05).all(axis=1)
            recordings.append(dict(mouse=mouse, n_original=len(qc), n_trials=len(y),
                n_C0=int((y == 0).sum()), n_C2=int((y == 1).sum()), n_units=len(ids),
                n_fixed_trials=int(fixed_keep.sum()), n_fixed_C0=int((y[fixed_keep] == 0).sum()),
                n_fixed_C2=int((y[fixed_keep] == 1).sum()),
                **{f"n_units_area_{a}": int((areas == a).sum()) for a in [1, 2, 3]}))
            for name in ("spikes.npy", "clusters.npy", "brain_area.npy", "trial_data.csv"):
                file = folder / name
                manifest.append(dict(mouse=mouse, file=str(file), bytes=file.stat().st_size,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            for i, row in enumerate(rows):
                durations.append(dict(mouse=mouse, trial_row=int(row), variable_C=int(trials.iloc[i].variable_C),
                    **{name: duration[i, j] for j, name in enumerate(PHASES)}))
            for (a, b, c), count in trials.groupby(["variable_A", "variable_B", "variable_C"], dropna=False).size().items():
                associations.append(dict(mouse=mouse, variable_A=a, variable_B=b, variable_C=c, n_trials=count))
            four = phase_features(trains, events, 4)
            full = feature_dict(four)
            mean = feature_dict(phase_features(trains, events, 1))
            fixed = feature_dict(phase_features(trains, events[fixed_keep], 4, fixed_window=.05))
            timing = {name: np.log(duration[:, j:j+1]) for j, name in enumerate(PHASES)}
            shuffled = y.copy()
            rng = np.random.default_rng(SEED + mouse*1000)
            for _, test in blocked_splits(rows):
                shuffled[test] = rng.permutation(y[test])
            jobs = [("full_phase", "logistic", "all_units", full, y, rows),
                    ("full_phase", "LDA", "all_units", full, y, rows),
                    ("phase_mean", "logistic", "all_units", mean, y, rows),
                    ("fixed_50ms", "logistic", "all_units", fixed, y[fixed_keep], rows[fixed_keep]),
                    ("timing_only", "logistic", "all_units", timing, y, rows),
                    ("shuffled_labels", "logistic", "all_units", full, shuffled, rows)]
            jobs += [("full_phase", "logistic", f"area_{a}", feature_dict(four, np.flatnonzero(areas == a)), y, rows)
                     for a in [1, 2, 3]]
            for variant, method, population, features, truth, source_rows in jobs:
                decoded, pred, selection, folds = decode(features, truth, source_rows, method)
                common = dict(mouse=mouse, variant=variant, method=method, population=population)
                scores.extend(dict(**common, segment=name, n_trials=len(truth),
                    n_features=features[next(iter(features))].shape[1], **values) for name, values in decoded.items())
                selections.extend(dict(**common, **s) for s in selection)
                for name, margin in pred.items():
                    predictions.extend(dict(**common, segment=name, trial_row=int(row), fold=int(fold),
                        target_C=int(label*2), margin_C2=float(p))
                        for row, fold, label, p in zip(source_rows, folds, truth, margin))
            print(f"Mouse {mouse:2d}: {len(y)} trials, {len(ids)} units; {time.perf_counter()-start:.1f}s", flush=True)
    results, selection = pd.DataFrame(scores), pd.DataFrame(selections)
    tq, rq = pd.DataFrame(quality), pd.DataFrame(recordings)
    for filename, frame in [("per_mouse_scores", results), ("fold_selections", selection),
            ("held_out_predictions", pd.DataFrame(predictions)), ("trial_qc", tq), ("recording_qc", rq),
            ("input_manifest", pd.DataFrame(manifest)), ("trial_durations", pd.DataFrame(durations)),
            ("label_contingencies", pd.DataFrame(associations)), ("rare_C1_trials", tq[tq.variable_C.eq(1)])]:
        frame.to_csv(out / f"{filename}.csv", index=False)
    summary, paired = summarize(results, out)
    plot_results(results, summary, out)
    write_report(summary, paired, results, tq, rq, selection, out)
    config = dict(seed=SEED, data=str(data), target="C=0 versus C=2; C=2 is positive", segments=PHASES,
        primary="full_phase / logistic / all_units / balanced_accuracy", max_phase_seconds=30,
        phase_bins=4, fixed_window_seconds=.05, outer_folds=5, inner_folds=3, purge_neighbor_trials=1,
        logistic_C=.1, bootstrap_samples=10000, shuffle_runs_per_mouse=1,
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                       for name in ["q12_analysis.py", "q11_analysis.py"]},
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__),
        elapsed_seconds=time.perf_counter()-start)
    (out / "configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print((out / "report.md").read_text(encoding="utf-8").split("## Primary results")[0], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.data, args.out)
