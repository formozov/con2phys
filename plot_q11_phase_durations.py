"""Describe original Q11 phase durations before temporal binning.

Uses the retained primary-analysis trials, including trials later excluded only
from the fixed-50-ms control. Histograms are descriptive and pool trials; they
do not weight mice equally or perform hypothesis tests.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EVENTS = ("trial_start", "stim_start", "outcome", "trial_end")
PHASES = ("foreperiod", "stimulus_to_outcome", "outcome_to_end")
TITLES = ("Foreperiod\nTrial start to stimulus", "Stimulus to outcome",
          "Outcome to trial end")
COLORS = ("#3575b5", "#dd8132", "#8055a7")


def describe(frame, scope):
    rows = []
    for phase in PHASES:
        x = frame[phase].to_numpy()
        q = np.quantile(x, [.01, .25, .5, .75, .95, .99])
        rows.append(dict(**scope, phase=phase, n_trials=len(x), n_mice=frame.mouse.nunique(),
                         mean_s=x.mean(), sd_s=x.std(ddof=1) if len(x) > 1 else np.nan,
                         min_s=x.min(), p01_s=q[0], q25_s=q[1], median_s=q[2],
                         q75_s=q[3], p95_s=q[4], p99_s=q[5], max_s=x.max(),
                         iqr_s=q[3]-q[1]))
    return rows


def bin_edges(x, upper):
    """Freedman-Diaconis width, bounded to keep plots readable."""
    width = 2*np.subtract(*np.percentile(x, [75, 25]))/np.cbrt(len(x))
    n = int(np.ceil(upper/width)) if width > 0 else 60
    return np.linspace(0., upper, min(240, max(35, n))+1)


def histogram_figure(frame, title, stem, by_label=False):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for col, (phase, phase_title, color) in enumerate(zip(PHASES, TITLES, COLORS)):
        x = frame[phase].to_numpy()
        q99 = np.quantile(x, .99)
        for row, upper in enumerate((x.max(), q99)):
            ax = axes[row, col]
            edges = bin_edges(x, upper)
            if by_label:
                for label, label_color in ((0, "#248c80"), (1, "#bd527c")):
                    values = frame.loc[frame.variable_A == label, phase].to_numpy()
                    if not len(values):
                        continue
                    count, _ = np.histogram(values, bins=edges)
                    # Normalize by ALL trials of this label, even on the zoom.
                    density = count/(len(values)*np.diff(edges))
                    ax.stairs(density, edges, color=label_color, linewidth=1.6,
                              label=f"A={label}: n={len(values):,}")
                ax.set_ylabel("Probability density (1/s)")
            else:
                ax.hist(x, bins=edges, color=color, edgecolor="white", linewidth=.2)
                ax.axvline(np.median(x), color="#222222", linestyle="--", linewidth=1.3,
                           label=f"Median {np.median(x):.3f} s")
                ax.axvline(x.mean(), color="#a12323", linestyle=":", linewidth=1.7,
                           label=f"Mean {x.mean():.3f} s")
                ax.set_ylabel("Trial count")
            if row == 0:
                ax.set_yscale("log")
                ax.set_title(f"{phase_title}\nFull range; logarithmic y-axis", fontsize=11)
            else:
                ax.set_title(f"Detail: 0 to pooled 99th percentile ({q99:.3f} s)\n"
                             f"{int((x > q99).sum()):,} longer trials outside this view", fontsize=10)
            ax.set(xlim=(0, upper), xlabel="Original phase duration (seconds)")
            ax.legend(fontsize=8, frameon=False, loc="upper right")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=".9", linewidth=.5)
            ax.set_axisbelow(True)
    extra = " | Distributions by A label" if by_label else ""
    fig.suptitle(f"Q11 | {title} | Original phase durations{extra}\n"
                 f"{len(frame):,} retained trials, {frame.mouse.nunique()} mice; before division into four bins", fontsize=15)
    note = "Retained primary-analysis trials only; original QC excludes phases >30 s. Pooled plots weight trials equally."
    if by_label:
        note += " Densities use all trials within each label, including tails outside detail views."
    else:
        note += " Top: all retained durations. Bottom: closer view, with longer trials counted above."
    fig.text(.5, .015, note, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .91), h_pad=3, w_pad=2)
    fig.savefig(stem.with_suffix(".png"), dpi=170, facecolor="white")
    # Vector versions for the two pooled figures.
    if frame.mouse.nunique() > 1:
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def run(results, out):
    qc = pd.read_csv(results / "trial_qc.csv")
    trials = qc.loc[qc.status == "ok", ["mouse", "trial_row", "variable_A", *EVENTS]].copy()
    durations = np.diff(trials[list(EVENTS)].to_numpy(), axis=1)
    if not np.isfinite(durations).all() or (durations <= 0).any() or (durations > 30).any():
        raise ValueError("Retained phase durations disagree with Q11 QC")
    for i, phase in enumerate(PHASES):
        trials[phase] = durations[:, i]
    trials["total_trial_duration_s"] = durations.sum(axis=1)
    if not np.allclose(trials.total_trial_duration_s, trials.trial_end-trials.trial_start):
        raise ValueError("Phase durations do not sum to trial duration")
    recording_qc = pd.read_csv(results / "recording_qc.csv")
    expected = recording_qc.set_index("mouse").n_trials.sort_index()
    pd.testing.assert_series_equal(trials.groupby("mouse").size().sort_index(), expected,
                                   check_names=False, check_dtype=False)
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trial_phase_durations.csv", index=False)
    pooled = pd.DataFrame(describe(trials, dict(scope="all_mice")))
    pooled.to_csv(out / "phase_duration_statistics.csv", index=False)
    by_mouse, by_label = [], []
    for mouse, group in trials.groupby("mouse"):
        by_mouse.extend(describe(group, dict(mouse=mouse)))
        for label, subgroup in group.groupby("variable_A"):
            by_label.extend(describe(subgroup, dict(scope="mouse", mouse=mouse, variable_A=label)))
    for label, group in trials.groupby("variable_A"):
        by_label.extend(describe(group, dict(scope="all_mice", mouse="all", variable_A=label)))
    pd.DataFrame(by_mouse).to_csv(out / "phase_duration_statistics_by_mouse.csv", index=False)
    pd.DataFrame(by_label).to_csv(out / "phase_duration_statistics_by_A.csv", index=False)
    histogram_figure(trials, "All mice", out / "phase_duration_histograms")
    histogram_figure(trials, "All mice", out / "phase_duration_histograms_by_A", by_label=True)
    per_mouse = out / "per_mouse"
    per_mouse.mkdir(exist_ok=True)
    for mouse, group in trials.groupby("mouse"):
        histogram_figure(group, f"Mouse {mouse:02d}", per_mouse / f"mouse_{mouse:02d}_phase_durations")
    metadata = dict(source="q11_results/trial_qc.csv", inclusion="status == ok (primary analysis)",
                    units="seconds", n_trials=len(trials), n_mice=int(trials.mouse.nunique()),
                    excluded_qc_trials=int((qc.status != "ok").sum()),
                    qc_max_phase_seconds=30, pre_binning=True, weighting="equal weight per trial",
                    sd="sample SD (ddof=1)", detail_upper_percentile=99,
                    by_label_density="count / (all trials of that label * bin width)",
                    rejected_trials="Excluded; inspect trial_qc.csv for their timestamps and reasons")
    (out / "plot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pooled[["phase", "n_trials", "mean_s", "sd_s", "median_s", "q25_s", "q75_s", "min_s", "max_s"]].to_string(index=False))
    print(f"Saved 20 PNG histograms, 2 PDFs and statistics in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "q11_results")
    parser.add_argument("--out", type=Path, default=ROOT / "q11_results" / "phase_durations")
    args = parser.parse_args()
    run(args.results, args.out)
