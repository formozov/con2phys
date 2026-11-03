"""Additional Q11 analyses: RBF SVM, shrinkage LDA, and direct discrete MI.

Reuses trial QC, phase features, blocked splits, and neuron seeds from q11_analysis.
Original logistic-regression results are preserved. Raw inputs are read only.
"""
from pathlib import Path
from itertools import combinations, repeat
from concurrent.futures import ProcessPoolExecutor
import os
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.special import xlogy
import sklearn
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import q11_analysis as q

OUT = q.OUT / "additional_methods"
METHODS = ("SVM_RBF", "LDA_shrinkage")
CS = (.1, 1., 10.)
N_PERM = 200
MARKER = "## Additional methods: mutual information, SVM and LDA"


def fit_decision(x, y, train, test, method, c=1.):
    """No probability calibration: scores are margins/log posterior odds."""
    if len(np.unique(y[train])) != 2:
        raise ValueError("Need both classes in every training fold.")
    keep = np.ptp(x[train], axis=0) > 0
    if not keep.any():
        return np.zeros(len(test))
    scaler = StandardScaler().fit(x[train][:, keep])
    a, b = scaler.transform(x[train][:, keep]), scaler.transform(x[test][:, keep])
    if method == "SVM_RBF":
        model = SVC(C=c, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=128)
    elif method == "LDA_shrinkage":
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[.5, .5])
    else:
        raise ValueError(method)
    model.fit(a, y[train])
    return model.decision_function(b)


def decision_metrics(y, margin):
    return dict(balanced_accuracy=balanced_accuracy_score(y, margin >= 0),
                roc_auc=roc_auc_score(y, margin))


def nested_decode(features, y, rows, method):
    """Joint inner selection of phase representation and SVM C; five outer blocks."""
    names = list(features)
    grid = CS if method == "SVM_RBF" else (1.,)
    prediction = {name: np.full(len(y), np.nan) for name in names + ["nested_selected"]}
    selection, folds = [], np.full(len(y), -1)
    for fold, (train, test) in enumerate(q.blocked_splits(rows)):
        best_per_phase = []
        for name in names:
            options = []
            for c in grid:
                inner_margin = np.full(len(train), np.nan)
                for itrain, itest in q.blocked_splits(rows[train], 3):
                    inner_margin[itest] = fit_decision(features[name], y, train[itrain], train[itest], method, c)
                options.append(balanced_accuracy_score(y[train], inner_margin >= 0))
            best_c = int(np.argmax(options))
            best_per_phase.append(options[best_c])
            prediction[name][test] = fit_decision(features[name], y, train, test, method, grid[best_c])
            selection.append(dict(fold=fold, representation=name, C=grid[best_c] if method == "SVM_RBF" else np.nan,
                inner_balanced_accuracy=options[best_c], selected=False,
                n_train=len(train), n_test=len(test)))
        best = int(np.argmax(best_per_phase))
        prediction["nested_selected"][test] = prediction[names[best]][test]
        selection[-len(names)+best]["selected"] = True
        folds[test] = fold
    return {name: decision_metrics(y, v) for name, v in prediction.items()}, prediction, selection, folds


def discretize_phase_rates(phase_arrays, rows):
    """Training-only quartiles for each neuron's phase-average firing rate.

    The same fitted cut points transform each held-out block. Repeated quantiles
    collapse, preserving the point mass at zero without random jitter.
    """
    n, _, nunit = phase_arrays[0].shape
    code = np.zeros((n, 3, nunit), dtype=np.int16)
    for phase, features in enumerate(phase_arrays):
        # Recover tied rates despite sqrt/square and floating timestamp arithmetic.
        # Micro-Hz precision is far finer than the resolution of any retained window.
        rate = np.round((features**2).mean(axis=1), 6)
        for train, test in q.blocked_splits(rows):
            quantiles = np.quantile(rate[train], [.25, .5, .75], axis=0)
            for unit in range(nunit):
                cuts = np.unique(quantiles[:, unit])
                code[test, phase, unit] = np.searchsorted(cuts, rate[test, unit], side="right")
    # Base-4 joint response has at most 64 states per neuron, not 64**nunit.
    return {**{name: code[:, i, :] for i, name in enumerate(q.PHASES)},
            "all_phases": code[:, 0, :] + 4*code[:, 1, :] + 16*code[:, 2, :]}


def mi_columns(y, codes, n_states=64):
    """Empirical discrete I(A;response) per column, in bits under observed P(A)."""
    y, codes = np.asarray(y, int), np.asarray(codes, int)
    if codes.ndim != 2 or len(y) != len(codes) or not np.isin(y, [0, 1]).all():
        raise ValueError("Need binary labels and a trials x responses code array.")
    if (codes < 0).any() or (codes >= n_states).any():
        raise ValueError("Invalid response state.")
    k = codes.shape[1]
    index = codes + n_states*np.arange(k)[None, :] + n_states*k*y[:, None]
    counts = np.bincount(index.ravel(), minlength=2*k*n_states).reshape(2, k, n_states)
    joint = counts/len(y)
    independent = joint.sum(axis=2, keepdims=True)*joint.sum(axis=0, keepdims=True)
    ratio = np.divide(joint, independent, out=np.ones_like(joint), where=independent > 0)
    return xlogy(joint, ratio).sum(axis=(0, 2))/np.log(2)


def direct_mi(phase_arrays, y, rows, seed, n_perm=N_PERM):
    """Observed MI minus mean within-block label-shuffle MI, per neuron.

    This is permutation-excess MI, not an unbiased estimate under alternatives.
    All-phase joint MI is fixed in advance; phase-specific estimates are descriptive.
    """
    codes = discretize_phase_rates(phase_arrays, rows)
    nunit = phase_arrays[0].shape[-1]
    names = list(codes)
    joined = np.concatenate(list(codes.values()), axis=1)
    raw = mi_columns(y, joined).reshape(len(names), nunit)
    null = np.zeros_like(raw)
    rng = np.random.default_rng(seed)
    blocks = [test for _, test in q.blocked_splits(rows)]
    for _ in range(n_perm):
        shuffled = y.copy()
        for block in blocks:
            shuffled[block] = rng.permutation(y[block])
        null += mi_columns(shuffled, joined).reshape(len(names), nunit)/n_perm
    return {name: dict(mi_raw_bits=raw[i], mi_null_bits=null[i], mi_excess_bits=raw[i]-null[i])
            for i, name in enumerate(names)}


def holm(values):
    values = np.asarray(values, float)
    adjusted = np.empty(len(values))
    last = 0.
    for rank, k in enumerate(np.argsort(values)):
        last = max(last, min(1., values[k]*(len(values)-rank)))
        adjusted[k] = last
    return adjusted


def summarize(repeats, out):
    # Keep metrics in long form so neural MI and decoding cannot be mistaken for the same quantity.
    per_mouse = repeats.groupby(["method", "variant", "representation", "mouse", "brain_area", "metric"], as_index=False).value.mean()
    per_mouse.to_csv(out / "per_mouse.csv", index=False)
    summaries, contrasts = [], []
    for key, g in per_mouse.groupby(["method", "variant", "representation", "metric"]):
        method, variant, representation, metric = key
        wide = g.pivot(index="mouse", columns="brain_area", values="value").reindex(columns=q.AREAS).dropna()
        v = wide.to_numpy()
        if len(v) < 2:
            continue
        rng = np.random.default_rng(q.SEED)
        boot = v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1)
        common = dict(method=method, variant=variant, representation=representation, metric=metric, n_mice=len(v))
        for j, area in enumerate(q.AREAS):
            summaries.append(dict(**common, brain_area=area, estimate=v[:, j].mean(),
                ci_low=np.quantile(boot[:, j], .025), ci_high=np.quantile(boot[:, j], .975)))
        tests = []
        for i, j in combinations(range(3), 2):
            d = v[:, i]-v[:, j]
            extreme = 0
            for start in range(0, 2**len(v), 4096):
                ids = np.arange(start, min(start+4096, 2**len(v)), dtype=np.uint64)
                signs = 2*((ids[:, None] >> np.arange(len(v), dtype=np.uint64)) & 1).astype(float)-1
                extreme += (np.abs((signs*d).mean(axis=1)) >= abs(d.mean())-1e-12).sum()
            delta = boot[:, i]-boot[:, j]
            tests.append(dict(**common, area_a=q.AREAS[i], area_b=q.AREAS[j], difference=d.mean(),
                ci_low=np.quantile(delta, .025), ci_high=np.quantile(delta, .975), p=extreme/2**len(v)))
        for t, adjusted in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm_within_method"] = adjusted
        contrasts.extend(tests)
    summary, paired = pd.DataFrame(summaries), pd.DataFrame(contrasts)
    paired["p_holm_across_methods"] = np.nan
    # Nine exploratory contrasts per variant: 3 area pairs x (SVM, LDA, direct MI).
    for variant in ("matched", "fixed_50ms"):
        use = (paired.variant.eq(variant) & ((paired.method.isin(METHODS) & paired.metric.eq("balanced_accuracy") & paired.representation.eq("nested_selected"))
              | (paired.method.eq("direct_MI") & paired.metric.eq("mi_excess_bits") & paired.representation.eq("all_phases"))))
        paired.loc[use, "p_holm_across_methods"] = holm(paired.loc[use, "p"].to_numpy())
    summary.to_csv(out / "area_summary.csv", index=False)
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    return per_mouse, summary, paired


def plot(summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, method, metric, representation in zip(axes, (*METHODS, "direct_MI"),
            ("balanced_accuracy", "balanced_accuracy", "mi_excess_bits"),
            ("nested_selected", "nested_selected", "all_phases")):
        factor = 100 if metric == "balanced_accuracy" else 1
        for offset, variant, marker in ((-.07, "matched", "o"), (.07, "fixed_50ms", "s")):
            g = summary.query("method == @method and metric == @metric and representation == @representation and variant == @variant").sort_values("brain_area")
            ax.errorbar(g.brain_area+offset, factor*g.estimate,
                yerr=factor*np.array([g.estimate-g.ci_low, g.ci_high-g.estimate]),
                fmt=marker, capsize=4, label="Full phases" if variant == "matched" else "Fixed 50 ms")
        ax.set(xticks=q.AREAS, xlabel="Brain area", title=method.replace("_", " "),
               ylabel="Balanced accuracy (%)" if factor == 100 else "Mean permutation-excess MI (bits/neuron)")
        ax.axhline(50 if factor == 100 else 0, color="k", ls="--", lw=1)
        ax.legend(fontsize=8)
    fig.savefig(out / "method_comparison.png", dpi=180)
    plt.close(fig)


def write_report(summary, paired, out):
    lines = [MARKER, "", "These are additional exploratory analyses; the original logistic analysis above is preserved. All methods use the original trial exclusions, matched neuron subsets, chronological folds and one-neighbor purge. Inter-trial activity is excluded.", "",
        "### Population decoding: SVM and LDA", "",
        "SVM uses an RBF kernel, gamma='scale', balanced class weights and C in {0.1, 1, 10}. C and temporal representation are jointly selected using three inner chronological folds, separately in each of five outer folds. Training-only scaling and removal of constant training features precede fitting. No SVM probability calibration is used; decisions use margin >=0.", "",
        "LDA uses the lsqr solver, automatic covariance shrinkage and equal class priors. It uses the same training-only preprocessing, nested temporal choice, held-out folds and threshold at log posterior odds >=0. Matched analyses average five neuron subsets; fixed-window analyses average three. Each shuffled-label diagnostic reruns the full nested pipeline on one subset.", "",
        "| Method | Exposure | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] |", "|---|---|---:|---:|---:|"]
    for method in METHODS:
        for variant in ("matched", "fixed_50ms", "shuffled_labels"):
            g = summary.query("method == @method and variant == @variant and metric == 'balanced_accuracy' and representation == 'nested_selected'").set_index("brain_area")
            lines.append(f"| {method} | {variant} | " + " | ".join(f"{100*g.loc[a,'estimate']:.2f}% [{100*g.loc[a,'ci_low']:.2f}, {100*g.loc[a,'ci_high']:.2f}]" for a in q.AREAS) + " |")
    lines += ["", "### Direct mutual information", "",
        "For each neuron, calculate its mean firing rate separately in each phase. Round rates to micro-Hz precision to preserve ties despite floating timestamp arithmetic. Use training-fold quartiles to discretize each phase rate into at most four response categories, then apply those cut points to held-out trials. Tied quantiles collapse; there is no random jitter. Form a joint three-phase response (at most 64 states per neuron). This covers the entire trial without selecting the highest observed phase MI. Phase-specific MI is also exported as a descriptive analysis.", "",
        "Compute empirical I(A;response) under each mouse's observed class prior, in bits. Average MI over matched neurons and five subsets (three subsets for fixed windows), then equally over mice. The area statistic is **average single-neuron information, not joint population information**. It cannot capture population synergy and should not be directly equated with decoder accuracy or summed to obtain population MI.", "",
        f"Subtract each neuron's mean MI from {N_PERM} independent A shuffles within each chronological outer block. The same shuffled labels are shared across neurons and areas. This permutation-excess MI corrects the observed null baseline, including chance associations from sparse response tables; it is not generally unbiased under the alternative. Negative estimates are retained. Within-block shuffling assumes exchangeability inside each block and does not fully preserve serial label dependencies or remove timing confounds. The discretization itself is label independent.", "",
        "| Exposure | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] | Units |", "|---|---:|---:|---:|---|"]
    for variant in ("matched", "fixed_50ms"):
        g = summary.query("method == 'direct_MI' and variant == @variant and metric == 'mi_excess_bits' and representation == 'all_phases'").set_index("brain_area")
        lines.append(f"| {variant} | " + " | ".join(f"{g.loc[a,'estimate']:.4f} [{g.loc[a,'ci_low']:.4f}, {g.loc[a,'ci_high']:.4f}]" for a in q.AREAS) + " | bits/neuron per trial, observed prior |")
    lines += ["", "### Paired comparisons and interpretation", "",
        "Confidence intervals use 10,000 paired mouse bootstraps. Exact paired sign-flip tests compare areas. For each exposure separately, Holm correction covers all nine additional contrasts: three area pairs for SVM balanced accuracy, LDA balanced accuracy, and all-phase permutation-excess single-neuron MI. Fixed windows are an exploratory sensitivity analysis, not independent confirmation. Unadjusted confidence intervals need not agree with multiplicity-adjusted significance. The decoder and MI analyses answer different operational questions.", "",
        "| Method | Exposure | Contrast | Difference | Holm p (9 contrasts) |", "|---|---|---|---:|---:|"]
    chosen = paired[paired.p_holm_across_methods.notna()]
    for r in chosen.itertuples():
        factor = 100 if r.metric == "balanced_accuracy" else 1
        unit = " pp" if factor == 100 else " bits/neuron"
        lines.append(f"| {r.method} | {r.variant} | {r.area_a} minus {r.area_b} | {factor*r.difference:.4f}{unit} | {r.p_holm_across_methods:.5g} |")
    lines += [""]
    for method in (*METHODS, "direct_MI"):
        metric, representation = ("mi_excess_bits", "all_phases") if method == "direct_MI" else ("balanced_accuracy", "nested_selected")
        for variant in ("matched", "fixed_50ms"):
            g = summary.query("method == @method and variant == @variant and metric == @metric and representation == @representation")
            top = int(g.sort_values("estimate").iloc[-1].brain_area)
            tests = chosen[(chosen.method == method) & (chosen.variant == variant)]
            relevant = tests[(tests.area_a == top) | (tests.area_b == top)]
            winner = len(relevant) == 2 and all((r.difference if r.area_a == top else -r.difference) > 0 and r.p_holm_across_methods < .05 for r in relevant.itertuples())
            lines.append(f"- {method}, {variant}: area {top} has the highest mean; " + ("it exceeds both alternatives after correction." if winner else "no uniquely superior area is established after correction."))
    lines += ["", "The full-phase analysis still depends on variable exposure and phase timing. The fixed control uses only the first 50 ms of each phase; it removes exposure variation but can miss later information. Neither analysis establishes information unique to A after conditioning on timing, B, C or behavior. Because phase durations almost perfectly predict A, timing remains a major interpretive limitation. Direct MI is sensitive to discretization, response-table sparsity and the observed class imbalance; it is not a model-free estimate of all information available in an area.", "",
        "### Reproduction and artifacts", "",
        "Run `python q11_methods.py`, then `python build_q11_notebook.py`. Existing per-mouse checkpoints are reused only when code, settings, inputs and software match; use --force to recompute. Results are in q11_results/additional_methods, including raw/null/excess per-neuron MI, repeat scores, per-mouse summaries, paired contrasts, SVM C/phase choices, neuron IDs, held-out margins and source trial rows. configuration.json records versions, hashes and settings. The main report and notebook include these additions.", "",
        "![Additional methods](additional_methods/method_comparison.png)", "",
        "References: [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html), [shrinkage LDA](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html), [discrete MI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html). MI implementation is validated against sklearn's estimator, converting nats to bits.", ""]
    content = "\n".join(lines)
    (out / "report.md").write_text(content.replace("additional_methods/method_comparison.png", "method_comparison.png"), encoding="utf-8")
    main_report = out.parent / "report.md"
    if main_report.exists():
        base = main_report.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
        main_report.write_text(base+"\n\n"+content, encoding="utf-8")


def process_recording(folder, checkpoint, signature, force=False):
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        mouse = int(folder.name)
        cache = checkpoint/f"mouse_{mouse}_{signature[:16]}.json"
        if cache.exists() and not force:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            print(f"Mouse {mouse}: verified checkpoint", flush=True)
        else:
            ids, areas, trains, trials, rows, _ = q.load_recording(folder)
            events = trials[list(q.EVENTS)].to_numpy(float)
            keep = (np.diff(events, axis=1) >= .05).all(axis=1)
            modes = {"matched": (q.phase_features(trains, events), trials.variable_A.to_numpy(int), rows, 5),
                     "fixed_50ms": (q.phase_features(trains, events[keep], fixed_window=.05), trials.variable_A.to_numpy(int)[keep], rows[keep], 3)}
            score_rows, selection_rows, prediction_rows, unit_rows, mi_rows = ([] for _ in range(5))
            nmatch = min(int((areas == a).sum()) for a in q.AREAS)
            for variant, (phase, y, trial_rows, repeats) in modes.items():
                information = direct_mi(phase, y, trial_rows, q.SEED+mouse*10000)
                for representation, stats in information.items():
                    mi_rows.extend(dict(mouse=mouse, brain_area=int(areas[j]), cluster_id=int(ids[j]),
                        variant=variant, representation=representation, n_trials=len(y),
                        **{name: float(values[j]) for name, values in stats.items()}) for j in range(len(ids)))
                for area in q.AREAS:
                    available = np.flatnonzero(areas == area)
                    for repeat in range(repeats):
                        rng = np.random.default_rng(q.SEED+mouse*1000+area*100+repeat)
                        chosen = np.sort(rng.choice(available, nmatch, replace=False))
                        common = dict(mouse=mouse, brain_area=area, variant=variant, repeat=repeat)
                        unit_rows.extend(dict(**common, cluster_id=int(ids[j])) for j in chosen)
                        features = q.reshape_features(phase, chosen)
                        for representation, stats in information.items():
                            score_rows.extend(dict(**common, method="direct_MI", representation=representation,
                                metric=metric, value=float(values[chosen].mean())) for metric, values in stats.items())
                        for method in METHODS:
                            decoded, predictions, selected, folds = nested_decode(features, y, trial_rows, method)
                            score_rows.extend(dict(**common, method=method, representation=name, metric=metric, value=value)
                                for name, metrics in decoded.items() for metric, value in metrics.items())
                            selection_rows.extend(dict(**common, method=method, **s) for s in selected)
                            prediction_rows.extend(dict(**common, method=method, trial_row=int(row), fold=int(fold),
                                variable_A=int(label), decision_score=float(margin), predicted_A=int(margin >= 0))
                                for row, fold, label, margin in zip(trial_rows, folds, y, predictions["nested_selected"]))
                print(f"Mouse {mouse}, {variant} complete; elapsed {time.perf_counter()-started:.1f}s", flush=True)
            # Identical shuffled labels across areas; all tuning is repeated under the shuffle.
            phase, y, trial_rows, _ = modes["matched"]
            shuffled = np.random.default_rng(q.SEED+mouse+9000).permutation(y)
            for area in q.AREAS:
                available = np.flatnonzero(areas == area)
                rng = np.random.default_rng(q.SEED+mouse*1000+area*100)
                chosen = np.sort(rng.choice(available, nmatch, replace=False))
                common = dict(mouse=mouse, brain_area=area, variant="shuffled_labels", repeat=0)
                for method in METHODS:
                    decoded, _, selected, _ = nested_decode(q.reshape_features(phase, chosen), shuffled, trial_rows, method)
                    score_rows.extend(dict(**common, method=method, representation=name, metric=metric, value=value)
                        for name, metrics in decoded.items() for metric, value in metrics.items())
                    selection_rows.extend(dict(**common, method=method, **s) for s in selected)
            payload = dict(scores=score_rows, selections=selection_rows, predictions=prediction_rows,
                units=unit_rows, mi=mi_rows, qc=[dict(mouse=mouse, n_trials=len(y), n_fixed_trials=int(keep.sum()), n_matched=nmatch)])
            cache.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main(data=q.DATA, out=OUT, force=False, workers=None):
    workers = max(1, min(4, os.cpu_count() or 1)) if workers is None else max(1, workers)
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seed=q.SEED, svm_C=CS, svm_gamma="scale", lda_shrinkage="auto", lda_priors=[.5, .5],
        matched_repeats=5, fixed_repeats=3, outer_folds=5, inner_folds=3, neighbor_purge=1,
        mi_quantiles=[.25, .5, .75], mi_rate_decimals=6, mi_permutations=N_PERM, mi_prior="observed", fixed_window_seconds=.05,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        base_source_sha256=hashlib.sha256(Path(q.__file__).read_bytes()).hexdigest(),
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__))
    manifest = []
    folders = q.discover(data)
    for folder in folders:
        for name in ("spikes.npy", "clusters.npy", "brain_area.npy", "trial_data.csv"):
            f = folder/name
            manifest.append(dict(mouse=int(folder.name), file=str(f), bytes=f.stat().st_size,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    config["input_manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint = out / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    all_scores, all_selections, all_predictions, all_units, all_mi, all_qc = ([] for _ in range(6))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        payloads = pool.map(process_recording, folders, repeat(checkpoint), repeat(signature), repeat(force))
        for payload in payloads:
            for target, key in zip((all_scores, all_selections, all_predictions, all_units, all_mi, all_qc),
                                   ("scores", "selections", "predictions", "units", "mi", "qc")):
                target.extend(payload[key])
    for name, rows in (("repeat_scores", all_scores), ("fold_selections", all_selections),
                       ("subset_units", all_units), ("unit_mutual_information", all_mi), ("recording_qc", all_qc)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(out/"held_out_predictions.csv.gz", index=False)
    pd.DataFrame(manifest).to_csv(out/"input_manifest.csv", index=False)
    _, summary, paired = summarize(pd.DataFrame(all_scores), out)
    plot(summary, out)
    write_report(summary, paired, out)
    config.update(signature=signature, workers=workers, elapsed_seconds=time.perf_counter()-started)
    (out/"configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Additional methods complete: {out}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=q.DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    main(args.data, args.out, args.force, args.workers)
