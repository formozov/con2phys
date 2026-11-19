"""Inspect Q1 paired differences and compare sign-flip and bootstrap-t tests.

Run: python q1_symmetry.py
Uses the saved, full-precision neuron rates in q7_results/unit_features.csv.
All 54 animal-area means must agree with Q1's saved output to its displayed
precision before any diagnostics are calculated. Q1 itself is not modified.
"""

import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew


ROOT = Path(__file__).resolve().parent
N_BOOTSTRAP = 200_000
SEED = 42


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1))
    )
    return adjusted


def exact_sign_flip(differences):
    n = len(differences)
    observed = abs(differences.mean())
    tolerance = 1e-12 * max(1, np.max(np.abs(differences)))
    extreme = 0
    for start in range(0, 2**n, 4096):
        ids = np.arange(start, min(start + 4096, 2**n), dtype=np.uint64)
        bits = (ids[:, None] >> np.arange(n, dtype=np.uint64)) & 1
        means = ((2 * bits.astype(float) - 1) @ differences) / n
        extreme += np.count_nonzero(abs(means) >= observed - tolerance)
    return extreme / 2**n


def load_verified_means():
    units = pd.read_csv(ROOT / "q7_results/unit_features.csv")
    keys = ["mouse", "brain_area", "cluster_id"]
    if units[keys + ["firing_rate_Hz"]].isna().any().any():
        raise ValueError("Missing identifiers or rates")
    if units.duplicated(keys).any() or not np.isfinite(units.firing_rate_Hz).all():
        raise ValueError("Duplicate neurons or nonfinite rates")
    if len(units) != 1449:
        raise ValueError("Unexpected number of neurons relative to saved Q1")
    np.testing.assert_allclose(
        units.firing_rate_Hz, units.n_spikes / units.duration_s, rtol=1e-12
    )
    means = units.groupby(["mouse", "brain_area"]).firing_rate_Hz.mean().unstack()
    means = means.reindex(columns=[1, 2, 3]).sort_index()
    if means.shape != (18, 3) or means.isna().any().any():
        raise ValueError("Expected 18 complete animals and three areas")

    notebook = json.loads((ROOT / "Q1.ipynb").read_text(encoding="utf-8"))
    saved = {}
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "reset_index(name=\"mean_firing_rate_Hz\")" not in source:
            continue
        for output in cell.get("outputs", []):
            for line in output.get("data", {}).get("text/plain", []):
                match = re.fullmatch(r"\s*\d+\s+(\d+)\s+(\d+)\s+([\d.]+)\s*", line)
                if match:
                    animal, area, value = match.groups()
                    saved[int(animal), int(area)] = float(value)
    if len(saved) != means.size:
        raise ValueError("Could not verify every animal-area mean against Q1")
    max_error = max(abs(means.loc[i, a] - saved[i, a]) for i, a in saved)
    if max_error > 0.500001e-6:
        raise ValueError("Neuron-rate table does not reproduce Q1's saved means")
    return means, max_error


def main():
    out = ROOT / "q1_symmetry_results"
    out.mkdir(exist_ok=True)
    means, max_error = load_verified_means()
    pairs = list(combinations([1, 2, 3], 2))
    labels = [f"Area {b} - Area {a}" for a, b in pairs]
    differences = np.column_stack([(means[b] - means[a]).to_numpy() for a, b in pairs])
    n = len(means)
    observed = differences.mean(axis=0)
    observed_t = observed / (differences.std(axis=0, ddof=1) / np.sqrt(n))
    centered = differences - observed
    rng = np.random.default_rng(SEED)
    extreme = np.zeros(3, dtype=int)
    # Resample animal rows together across all contrasts. The null-centered
    # differences have mean zero. Re-estimate the SE in every bootstrap sample.
    for start in range(0, N_BOOTSTRAP, 10_000):
        size = min(10_000, N_BOOTSTRAP - start)
        indices = rng.integers(0, n, size=(size, n))
        samples = centered[indices]
        se = samples.std(axis=1, ddof=1) / np.sqrt(n)
        if np.any(se == 0):
            raise ValueError("Degenerate bootstrap sample; no p-value reported")
        bootstrap_t = samples.mean(axis=1) / se
        extreme += (abs(bootstrap_t) >= abs(observed_t)).sum(axis=0)
    bootstrap_p = (extreme + 1) / (N_BOOTSTRAP + 1)
    flip_p = np.array([exact_sign_flip(differences[:, j]) for j in range(3)])

    rows = []
    for j, label in enumerate(labels):
        d = differences[:, j]
        q1, median, q3 = np.quantile(d, [0.25, 0.5, 0.75])
        loo_means = (d.sum() - d) / (n - 1)
        rows.append(dict(
            contrast=label, n_animals=n, mean_Hz=d.mean(), median_Hz=median,
            sample_skewness=skew(d, bias=False),
            quartile_skewness=(q3 + q1 - 2 * median) / (q3 - q1),
            minimum_Hz=d.min(), minimum_mouse=int(means.index[d.argmin()]),
            maximum_Hz=d.max(), maximum_mouse=int(means.index[d.argmax()]),
            leave_one_out_mean_min_Hz=loo_means.min(),
            leave_one_out_mean_max_Hz=loo_means.max(),
            p_sign_flip=flip_p[j], p_sign_flip_Holm=holm(flip_p)[j],
            p_bootstrap_t=bootstrap_p[j], p_bootstrap_t_Holm=holm(bootstrap_p)[j],
            bootstrap_p_MC_SE=np.sqrt(bootstrap_p[j] * (1 - bootstrap_p[j]) / N_BOOTSTRAP),
        ))
    results = pd.DataFrame(rows)
    means.rename_axis(columns="brain_area").to_csv(out / "animal_area_means.csv")
    pd.DataFrame(differences, index=means.index, columns=labels).to_csv(out / "paired_differences.csv")
    results.to_csv(out / "diagnostics.csv", index=False)

    # Plot the actual differences and a separate distribution-shape diagnostic.
    # Symmetry plots use the estimated median, rather than zero: a genuine
    # nonzero area difference must not be misidentified as asymmetric shape.
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), layout="constrained")
    for j, label in enumerate(labels):
        d = differences[:, j]
        order = np.argsort(d)
        ax = axes[j, 0]
        colors = ["#c44e52" if i == 14 else "#2878a0" for i in means.index[order]]
        ax.scatter(d[order], np.arange(n), c=colors, s=35)
        ax.set_yticks(np.arange(n), means.index[order])
        ax.axvline(0, color="0.7", linestyle=":", label="Zero")
        ax.axvline(d.mean(), color="#2878a0", label="Mean")
        ax.axvline(np.median(d), color="#c28024", linestyle="--", label="Median")
        ax.set(xlabel="Within-animal difference (Hz)", ylabel="Animal", title=label)
        ax.legend(fontsize=8, loc="best")
        ax = axes[j, 1]
        ordered = np.sort(d)
        median = np.median(d)
        left = median - ordered[: n // 2][::-1]
        right = ordered[-n // 2 :] - median
        limit = 1.1 * max(left.max(), right.max())
        ax.plot([0, limit], [0, limit], color="0.6", linestyle="--")
        ax.scatter(left, right, color="#2878a0", s=35)
        ax.set(xlim=(0, limit), ylim=(0, limit),
               xlabel="Lower-tail distance from median (Hz)",
               ylabel="Upper-tail distance from median (Hz)",
               title=f"Symmetry plot; sample skewness {skew(d, bias=False):+.2f}")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("Q1: symmetry diagnostics for 18 paired animal differences\n"
                 "Diagonal = matched tail distances; mouse 14 highlighted in red", fontsize=14)
    fig.savefig(out / "paired_difference_symmetry.png", dpi=180)
    fig.savefig(out / "paired_difference_symmetry.pdf")
    plt.close(fig)

    lines = [
        "# Q1 paired-difference symmetry check", "",
        "The saved full-precision rates in `q7_results/unit_features.csv` contain 1,449 neurons. "
        f"All 54 reconstructed animal-area means match Q1's displayed values within {max_error:.3g} Hz "
        "(the notebook displays six decimal places). This check uses those rates; it does not reload raw spikes.", "",
        "The assumption concerns the distribution of animal-level paired differences under the null. "
        "Plots centered at the observed median diagnose shape, not whether the effect is zero. "
        "A nonzero observed mean alone is not evidence against symmetry.", "",
        "## Descriptive shape diagnostics", "",
        "| Contrast | Mean (Hz) | Median (Hz) | Sample skewness | Quartile skewness |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results.itertuples():
        lines.append(f"| {row.contrast} | {row.mean_Hz:.3f} | {row.median_Hz:.3f} | "
                     f"{row.sample_skewness:+.3f} | {row.quartile_skewness:+.3f} |")
    lines += ["", "The two Area 1 contrasts have longer negative extremes, including mouse 14 "
              "(-10.398 Hz for Area 2 - Area 1; -10.214 Hz for Area 3 - Area 1). "
              "Area 3 - Area 2 has positive sample skewness. The sign of the quartile "
              "skewness differs from the third-moment skewness for the Area 1 contrasts, "
              "showing that tail behavior and central shape differ. Skewness near zero "
              "is necessary (when the third moment exists), but not sufficient, for symmetry. "
              "These are descriptive diagnostics, not formal symmetry p-values. "
              "With 18 animals, symmetry cannot be confirmed from these observations.", "",
              "## Sensitivity to the significance-test choice", "",
              f"The bootstrap-t test uses {N_BOOTSTRAP:,} resamples (seed {SEED}) of null-centered "
              "animal-level paired differences, recalculating the standard error in every resample. "
              "The same animal indices are used across contrasts. Two-sided p-values use "
              "(extreme + 1)/(B + 1). Holm correction is applied separately to the three "
              "sign-flip p-values and the three bootstrap-t p-values. Bootstrap-t is approximate; "
              "it does not make an exact sign-symmetry assumption and still needs independent "
              "representative animals and adequate sampling of the difference distribution.", "",
              "| Contrast | Sign-flip p, Holm | Bootstrap-t p, Holm |",
              "|---|---:|---:|"]
    for row in results.itertuples():
        lines.append(f"| {row.contrast} | {row.p_sign_flip_Holm:.5f} | {row.p_bootstrap_t_Holm:.5f} |")
    agree = np.array_equal(holm(flip_p) < .05, holm(bootstrap_p) < .05)
    lines += ["", f"The significance decisions at adjusted p < 0.05 {'agree' if agree else 'differ'} "
              "between the two procedures. This is a sensitivity check, not a rule to choose "
              "a test based on a preliminary symmetry test. The computed bootstrap-t p-values "
              "are a separate sensitivity analysis; Q1's stored outputs are unchanged.", "",
              "![Paired differences and symmetry plots](paired_difference_symmetry.png)", "",
              "## References", "",
              "- Hesterberg (2015), *What Teachers Should Know About the Bootstrap*: "
              "https://doi.org/10.1080/00031305.2015.1089789", "",
              "Reproduce: `python q1_symmetry.py`. Numerical diagnostics, raw paired differences, "
              "and animal-area means are saved alongside this report."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    provenance = dict(
        input="q7_results/unit_features.csv",
        input_sha256=hashlib.sha256((ROOT / "q7_results/unit_features.csv").read_bytes()).hexdigest(),
        Q1_max_mean_difference_Hz=max_error, bootstrap_replicates=N_BOOTSTRAP, seed=SEED,
        numpy_version=np.__version__, pandas_version=pd.__version__,
    )
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nReport and plots: {out}")


if __name__ == "__main__":
    main()
