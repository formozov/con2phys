"""Save Q11 trial/event timelines and the actual nested cross-validation splits.

Reads existing Q11 artifacts only; does not fit or modify any decoder.
Run: python plot_q11_splits.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from q11_analysis import blocked_splits, EVENTS


ROOT = Path(__file__).resolve().parent
COLORS = {"train": "#2878ae", "test": "#e68425", "purged": "#555555",
          "validation": "#e68425", "outer_test": "#eeeeee"}
PHASE_COLORS = ("#91b9dd", "#ebb85e", "#ae91c5")


def assignments(trials):
    """Use exactly the split function used by the original analysis."""
    rows = trials.trial_row.to_numpy()
    outer, inner = [], []
    for train, test in blocked_splits(rows):
        status = np.full(len(rows), "purged", dtype=object)
        status[train], status[test] = "train", "test"
        outer.append(status)
        nested = []
        for itrain, ival in blocked_splits(rows[train], 3):
            labels = np.full(len(rows), "outer_test", dtype=object)
            labels[status == "purged"] = "purged"
            labels[train] = "purged"
            labels[train[itrain]], labels[train[ival]] = "train", "validation"
            nested.append(labels)
        inner.append(nested)
    return outer, inner


def bars(ax, starts, ends, row, color, xmin, xmax, height=.65):
    keep = np.isfinite(starts) & np.isfinite(ends) & (ends > starts)
    keep &= (ends > xmin) & (starts < xmax)
    left = np.maximum(starts[keep], xmin)
    right = np.minimum(ends[keep], xmax)
    if len(left):
        ax.broken_barh(np.column_stack((left, right-left)),
                       (row-height/2, height), facecolors=color, edgecolors="none")


def status_bars(ax, starts, ends, labels, row, xmin, xmax):
    for status in ("outer_test", "train", "test", "validation", "purged"):
        keep = labels == status
        bars(ax, starts[keep], ends[keep], row, COLORS[status], xmin, xmax)


def decorate(ax, names, xmin, xmax):
    ax.set(xlim=(xmin, xmax), ylim=(len(names)-.35, -.8),
           yticks=np.arange(len(names)), yticklabels=names,
           xlabel="Recording time (minutes; original timestamps)")
    ax.grid(axis="x", color=".85", linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)


def timeline(trials, excluded, outer, mouse, variant, xmin, xmax, path):
    ev = trials[list(EVENTS)].to_numpy()/60
    starts, ends = ev[:, 0], ev[:, -1]
    fig, ax = plt.subplots(figsize=(20, 8))
    names = ["Retained trial", "Foreperiod: start to stimulus",
             "Stimulus to outcome", "Outcome to trial end", "Stimulus onset",
             "Outcome event", "Variable A = 0", "Variable A = 1", "Excluded trial (QC / short phase)" if variant != "matched" else "QC-excluded trial"]
    bars(ax, starts, ends, 0, "#bfc5ca", xmin, xmax)
    for phase, color in enumerate(PHASE_COLORS):
        right = ev[:, phase+1] if variant == "matched" else ev[:, phase]+.05/60
        bars(ax, ev[:, phase], right, phase+1, color, xmin, xmax)
    for col, row, color in ((1, 4, "#a76500"), (2, 5, "#763599")):
        shown = ev[:, col][(ev[:, col] >= xmin) & (ev[:, col] < xmax)]
        ax.vlines(shown, row-.32, row+.32, colors=color, linewidth=.7)
    for label, row, color in ((0, 6, "#289a88"), (1, 7, "#bd5b85")):
        keep = trials.variable_A.to_numpy() == label
        bars(ax, starts[keep], ends[keep], row, color, xmin, xmax)
    bad = excluded[list(EVENTS)].to_numpy()/60
    bars(ax, bad[:, 0], bad[:, -1], 8, "#cc3939", xmin, xmax)
    finite_start = bad[:, 0][np.isfinite(bad[:, 0])]
    finite_start = finite_start[(finite_start >= xmin) & (finite_start < xmax)]
    ax.vlines(finite_start, 7.65, 8.35, color="#cc3939", linewidth=1)
    for fold, labels in enumerate(outer):
        counts = {s: int((labels == s).sum()) for s in ("train", "test", "purged")}
        names.append(f"Fold {fold+1}: train {counts['train']}, test {counts['test']}, purge {counts['purged']}")
        status_bars(ax, starts, ends, labels, 9+fold, xmin, xmax)
    decorate(ax, names, xmin, xmax)
    if variant != "matched":
        for i in range(1, 4):
            names[i] += " (first 50 ms)"
        ax.set_yticklabels(names)
    variant_title = "Primary analysis" if variant == "matched" else "Fixed first-50-ms control"
    fig.suptitle(f"Q11 | Mouse {mouse:02d} | {variant_title} | {xmin:g}-{xmax:g} min", fontsize=16, y=.98)
    ax.set_title("Same trial splits for areas 1, 2 and 3 and every neuron subset; counts cover the full recording", fontsize=10, pad=14)
    legend = [Patch(color=COLORS[k], label=v) for k, v in
              (("train", "Training trial"), ("test", "Held-out test trial"), ("purged", "Purged neighbor"))]
    legend += [Patch(facecolor="white", edgecolor=".7", label="Blank gaps: ITI / no retained trial"),
               Patch(color="#cc3939", label="Excluded (start tick if duration invalid)")]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(.5, .025))
    fig.text(.5, .012, "Phase rows show candidate neural windows; the chosen phase varies by area/subset. Fold bars show trial membership; ITIs are excluded.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.24, right=.99, top=.87, bottom=.13)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def nested_timeline(trials, outer, inner, mouse, path):
    ev = trials[list(EVENTS)].to_numpy()/60
    starts, ends = ev[:, 0], ev[:, -1]
    xmin, xmax = 0., np.ceil(ends.max())
    fig, axes = plt.subplots(5, 1, figsize=(20, 14), sharex=True)
    for fold, ax in enumerate(axes):
        names = ["Outer training / test"]
        status_bars(ax, starts, ends, outer[fold], 0, xmin, xmax)
        for j, labels in enumerate(inner[fold]):
            names.append(f"Inner {j+1}: train {(labels == 'train').sum()}, validate {(labels == 'validation').sum()}")
            status_bars(ax, starts, ends, labels, j+1, xmin, xmax)
        decorate(ax, names, xmin, xmax)
        if fold != 4:
            ax.set_xlabel("")
        ax.set_title(f"Outer fold {fold+1}", loc="left", fontsize=11, weight="bold")
    fig.suptitle(f"Q11 | Mouse {mouse:02d} | Inner selection splits within each outer training set", fontsize=16, y=.985)
    legend = [Patch(color=COLORS[k], label=v) for k, v in
              (("train", "Train"), ("test", "Outer test / inner validation (by row)"),
               ("purged", "Purged"), ("outer_test", "Outer test unavailable to inner selection"))]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .015))
    fig.text(.5, .008, "All rows exclude ITIs. Identical split membership across brain areas; temporal/model selection may differ.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.24, right=.99, top=.94, bottom=.07, hspace=.5)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def run(results, out, mice=None, chunk_minutes=5.):
    if chunk_minutes <= 0:
        raise ValueError("chunk_minutes must be positive")
    qc = pd.read_csv(results / "trial_qc.csv")
    saved = pd.read_csv(results / "fold_selections.csv")
    fixed = pd.read_csv(results / "fixed_window_trials.csv")
    predictions = pd.read_csv(results / "held_out_predictions.csv",
                              usecols=["mouse", "brain_area", "variant", "repeat", "trial_row", "fold"])
    predictions = predictions.query("variant == 'matched' and repeat == 0")
    index, counts, memberships = [], [], []
    for mouse in sorted(qc.mouse.unique()):
        if mice and mouse not in mice:
            continue
        valid = qc[(qc.mouse == mouse) & (qc.status == "ok")].sort_values("trial_start").copy()
        rejected = qc[(qc.mouse == mouse) & (qc.status != "ok")]
        mouse_dir = out / f"mouse_{mouse:02d}"
        for variant in ("matched", "fixed_50ms"):
            trials = valid.copy()
            if variant == "fixed_50ms":
                incl = fixed[(fixed.mouse == mouse) & fixed.included]
                trials = trials[trials.trial_row.isin(incl.trial_row)].copy()
            excluded = pd.concat([rejected, valid[~valid.trial_row.isin(trials.trial_row)]])
            trials = trials.reset_index(drop=True)
            outer, inner = assignments(trials)
            for fold, labels in enumerate(outer):
                ntrain, ntest = int((labels == "train").sum()), int((labels == "test").sum())
                reference = saved[(saved.mouse == mouse) & (saved.variant == variant) & (saved.fold == fold)]
                if reference.empty or not ((reference.n_train == ntrain) & (reference.n_test == ntest)).all():
                    raise ValueError(f"Saved fold counts disagree: mouse {mouse}, {variant}, fold {fold}")
                if variant == "matched":
                    actual = predictions[(predictions.mouse == mouse) & (predictions.fold == fold)]
                    expected = set(trials.loc[labels == "test", "trial_row"])
                    if set(actual.brain_area) != {1, 2, 3}:
                        raise ValueError("Missing region predictions")
                    for area, group in actual.groupby("brain_area"):
                        if len(group) != ntest or set(group.trial_row) != expected:
                            raise ValueError(f"Saved test membership disagrees: {mouse}, {area}, {fold}")
                counts.append(dict(mouse=mouse, variant=variant, fold=fold+1, n_trials=len(trials),
                                   n_train=ntrain, n_test=ntest, n_purged=int((labels == "purged").sum())))
                member = trials[["mouse", "trial_row", "variable_A", *EVENTS]].copy()
                member["variant"], member["fold"] = variant, fold+1
                member["outer_status"] = labels
                for j, nested in enumerate(inner[fold]):
                    member[f"inner_{j+1}_status"] = nested
                memberships.append(member)
            destination = mouse_dir / variant
            destination.mkdir(parents=True, exist_ok=True)
            xmax = float(np.ceil(trials.trial_end.max()/60))
            path = destination / f"mouse_{mouse:02d}_{variant}_overview.png"
            timeline(trials, excluded, outer, mouse, variant, 0., xmax, path)
            index.append(dict(mouse=mouse, variant=variant, kind="overview", start_min=0, end_min=xmax,
                              path=path.relative_to(out).as_posix()))
            if variant == "matched":
                path = destination / f"mouse_{mouse:02d}_inner_splits.png"
                nested_timeline(trials, outer, inner, mouse, path)
                index.append(dict(mouse=mouse, variant=variant, kind="inner_splits", start_min=0, end_min=xmax,
                                  path=path.relative_to(out).as_posix()))
                detail_dir = destination / f"details_{chunk_minutes:g}min"
                detail_dir.mkdir(exist_ok=True)
                for left in np.arange(0., xmax, chunk_minutes):
                    right = min(left+chunk_minutes, xmax)
                    path = detail_dir / f"mouse_{mouse:02d}_{left:06.2f}_to_{right:06.2f}_min.png"
                    timeline(trials, excluded, outer, mouse, variant, left, right, path)
                    index.append(dict(mouse=mouse, variant=variant, kind="detail", start_min=left, end_min=right,
                                      path=path.relative_to(out).as_posix()))
            print(f"Mouse {mouse:02d}, {variant}: validated all saved outer folds and saved timelines", flush=True)
    if not index:
        raise ValueError("No matching mice")
    pd.DataFrame(index).to_csv(out / "image_index.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "fold_counts.csv", index=False)
    pd.concat(memberships, ignore_index=True).to_csv(out / "trial_split_membership.csv", index=False)
    saved[saved.mouse.isin([item["mouse"] for item in index]) & saved.variant.isin(["matched", "fixed_50ms"])].to_csv(out / "phase_selections.csv", index=False)
    print(f"Saved {len(index)} images in {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "q11_results")
    parser.add_argument("--out", type=Path, default=ROOT / "q11_results" / "split_timelines")
    parser.add_argument("--mice", type=int, nargs="+")
    parser.add_argument("--chunk-minutes", type=float, default=5.)
    args = parser.parse_args()
    run(args.results, args.out, args.mice, args.chunk_minutes)
