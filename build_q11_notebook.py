"""Create and execute the Q11 notebook with computed tables, figures and report."""
from pathlib import Path
import argparse
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def build(execute=True):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
    nb.cells = [
        md("""# Q11: Which brain area contains most information about variable A?

**Exclude inter-trial intervals.** The relevant trial segment cannot be chosen a priori.

This notebook compares anonymized brain areas 1, 2 and 3 using spike-based analyses of `variable_A`: logistic regression, RBF-SVM, shrinkage LDA and direct single-neuron mutual information. The decoders search all three trial phases and an all-phase representation inside training data, then evaluate the temporal choice on untouched trials. It includes computed answers, mouse-level uncertainty, paired comparisons, controls, and the full report.

The primary operational measure of information is **balanced accuracy (%)**, with chance at 50%; it is not the full neural Shannon mutual information."""),
        md("""## Load or reproduce

Run with `q11_analysis.py` and `q11_methods.py` beside this notebook. Computed tables and figures can be viewed without access to raw data. Set `RECOMPUTE=True` to rerun the full analysis, including MI, SVM and LDA, and change `DATA` if needed. A fresh `OUT` preserves previous results. Raw recordings and outputs from earlier questions are read only."""),
        code("""from pathlib import Path
import importlib
import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image, Code
import q11_analysis as analysis
import q11_methods as methods
importlib.reload(analysis)
importlib.reload(methods)

RECOMPUTE = False
DATA = analysis.DATA
OUT = analysis.OUT
if RECOMPUTE or not (OUT / 'report.md').exists():
    analysis.main(DATA, OUT)
METHODS_OUT = OUT / 'additional_methods'
if RECOMPUTE or not (METHODS_OUT / 'configuration.json').exists():
    methods.main(DATA, METHODS_OUT, force=RECOMPUTE)
if methods.MARKER not in (OUT / 'report.md').read_text(encoding='utf-8'):
    methods.write_report(pd.read_csv(METHODS_OUT / 'area_summary.csv'),
                         pd.read_csv(METHODS_OUT / 'paired_comparisons.csv'), METHODS_OUT)

summary = pd.read_csv(OUT / 'area_summary.csv')
paired = pd.read_csv(OUT / 'paired_comparisons.csv')
per_mouse = pd.read_csv(OUT / 'per_mouse.csv')
recordings = pd.read_csv(OUT / 'recording_qc.csv')
trials = pd.read_csv(OUT / 'trial_qc.csv')
selections = pd.read_csv(OUT / 'fold_selections.csv')
report = (OUT / 'report.md').read_text(encoding='utf-8')
print(f'{recordings.mouse.nunique()} mice; {recordings.n_trials.sum()} retained trials of {len(trials)}')
display(Markdown(report.split('## Data and exclusions')[0]))"""),
        md(r"""## Trial-only features and quality control

Use three non-overlapping phases: **trial start → stimulus**, **stimulus → outcome**, and **outcome → trial end**. Each phase has four equal relative-time bins. Features are square-root firing rates, $\sqrt{N/\Delta t}$, with exact bin durations. Every interval is half-open $[\mathrm{left},\mathrm{right})$ and contained within a valid trial. ITIs, padding and smoothing do not enter the features.

Exclude missing or non-increasing events, duplicates, nonbinary A, trials outside the observed spike span, trials overlapping the next trial, and phases exceeding 30 s. These choices are independent of neural decoding performance. They define the valid-trial population rather than repairing uncertain timestamps.

Within each mouse, use the same number of neurons per area (the smallest recorded area population), averaging five seeded random subsets. This avoids a direct advantage from recording more neurons in one area."""),
        code("""display(recordings)
display(trials.groupby(['mouse','status']).size().unstack(fill_value=0))"""),
        md("""## Choose the temporal representation without test leakage

For each mouse, area and neuron subset:

1. Hold out five contiguous chronological trial blocks in turn. Purge one neighboring retained trial on each side from training. The same outer blocks are used for every area.
2. Within the outer training set, use three blocked validation folds to choose among the three phases individually and their concatenation. Selection uses inner held-out balanced accuracy.
3. Fit training-only standardization and a linear logistic decoder (`C=0.1`, balanced class weights) on outer training trials. Score only the untouched outer block, at a fixed probability threshold of 0.5.
4. Pool outer predictions to calculate a score per subset, average subsets within mouse, then average mice. Folds and subsets do not count as independent replicates.

The primary comparison uses the nested selection score. Choosing the highest of the plotted outer phase scores would be biased. Chronological blocking measures generalization to held-out blocks within the same recording; it is not a forecast or across-mouse decoder."""),
        code("""display(Image(filename=str(OUT / 'decoding_summary.png')))
phase_summary = summary.query("variant == 'matched' and metric == 'balanced_accuracy'")
display(phase_summary[['representation','brain_area','n_mice','estimate','ci_low','ci_high']])
display(pd.crosstab(selections.query("variant == 'matched'").brain_area,
                    selections.query("variant == 'matched'").selected, normalize='index'))"""),
        md("""## Paired evidence and uncertainty

Mice receive equal weight. Resample paired mouse rows 10,000 times for percentile 95% confidence intervals. Compare areas with exact paired two-sided sign flips and Holm correction across the three primary balanced-accuracy contrasts. A unique winner requires superiority to both other areas at corrected p<0.05. The bootstrap is conditional on the fitted procedure; it does not fully propagate within-recording fitting and neuron-sampling uncertainty."""),
        code("""primary = per_mouse.query("variant == 'matched' and representation == 'nested_selected'")
display(primary.pivot(index='mouse', columns='brain_area', values='balanced_accuracy'))
display(paired.query("variant == 'matched' and representation == 'nested_selected' and metric == 'balanced_accuracy'"))"""),
        md("""## Sensitivity analyses and controls

Compare all recorded neurons, one mean-rate bin per phase (three matched subsets), phase durations alone, and one full-pipeline shuffled-label run per mouse. The same shuffle is used across areas. A single shuffle is a diagnostic, not a permutation significance test. Timing can covary with A; rate normalization and within-trial warping do not establish information unique to A.

**Durations alone decode A almost perfectly in this dataset.** An exploratory control therefore uses the first 50 ms of each phase in four fixed 12.5-ms bins, with three matched subsets and the same nested selection. Exclude additional trials with any phase shorter than 50 ms. This removes variable exposure from those features, but samples only a short part of each phase. It does not measure information unique to A after conditioning on timing or behavior.

Secondary metrics are ROC AUC and balanced-prior log-score gain. Log-score gain is a predictive information lower-bound estimate under a balanced prior, can be negative, and does not estimate total neural mutual information under the observed prior."""),
        code("""display(Image(filename=str(OUT / 'controls.png')))
display(summary.query("representation == 'nested_selected' and metric == 'balanced_accuracy'"))
display(summary.query("variant == 'matched' and representation == 'nested_selected' and metric != 'balanced_accuracy'"))
display(pd.read_csv(OUT / 'label_associations.csv'))"""),
        md(r"""## Additional methods: mutual information, SVM and LDA

**Population decoders.** RBF-SVM uses balanced class weights, `gamma='scale'`, and $C\in\{0.1,1,10\}$. The inner loop jointly selects C and the phase representation. Shrinkage LDA uses `solver='lsqr'`, `shrinkage='auto'`, and equal class priors. Both use training-only scaling, five outer chronological blocks, a neighbor purge, the original matched neuron subsets (five repeats), and fixed 50-ms controls (three repeats). SVM decisions use the signed margin; no probability calibration is fitted.

**Direct MI.** Discretize each neuron's phase-average firing rate using training-fold quartiles and combine its three phase codes into a joint response with at most 64 states. Compute $I(A;R)$ under the observed class prior, in bits, and subtract the mean estimate from 200 label shuffles within chronological blocks. Preserve negative permutation-excess estimates. This covers all phases without choosing the largest observed phase MI.

The direct area statistic averages **single-neuron MI**; it is not total population MI and does not capture population synergy. Raw MI, shuffled baseline and excess MI are exported separately. This null-baseline subtraction is not generally unbiased under alternatives.

These additions are exploratory. For each exposure, Holm correction covers nine area contrasts across SVM balanced accuracy, LDA balanced accuracy and all-phase excess MI. Timing remains a limitation for full-phase features; fixed windows sample only the beginning of each phase."""),
        code("""method_summary = pd.read_csv(METHODS_OUT / 'area_summary.csv')
method_paired = pd.read_csv(METHODS_OUT / 'paired_comparisons.csv')
display(Image(filename=str(METHODS_OUT / 'method_comparison.png')))
display(method_summary.query("method != 'direct_MI' and representation == 'nested_selected' and metric == 'balanced_accuracy'"))
display(method_summary.query("method == 'direct_MI' and representation == 'all_phases'"))
display(method_paired[method_paired.p_holm_across_methods.notna()])
method_selections = pd.read_csv(METHODS_OUT / 'fold_selections.csv')
display(method_selections.query('selected == True').groupby(['method','variant','representation']).size().rename('outer_fold_selections'))"""),
        md("""## Complete report

The report explains the quantitative answer, exclusions, procedure, controls and limitations. Its standalone version is `q11_results/report.md`."""),
        code("""# Figures are displayed above; omit relative image links in this notebook rendering.
report_text = chr(10).join(line for line in report.splitlines() if not line.startswith('!['))
display(Markdown(report_text))"""),
        md("""## Provenance and audit

`input_manifest.csv` hashes every raw input. Source trial rows, neuron subsets, fold selections and primary out-of-fold probabilities are exported. `test_q11_analysis.py` checks trial boundaries, absence of ITI contamination, chronological purging, recovery of a known signal, and invariance of a fold's choice and predictions to changes in its outer test labels. `test_q11_methods.py` additionally validates MI against an independent contingency-table implementation, recovery of joint XOR information, training-only discretization, signal recovery and test-label isolation for both added decoders, and silent-feature behavior.

Method references: [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html), [balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)."""),
        code("""display(json.loads((OUT / 'configuration.json').read_text()))
display(json.loads((METHODS_OUT / 'configuration.json').read_text()))
display(pd.read_csv(OUT / 'input_manifest.csv'))"""),
        md("## Analysis source\n\nThe implementation used for these results is shown below."),
        code("""display(Code(filename=str(Path(analysis.__file__)), language='python'))
display(Code(filename=str(Path(methods.__file__)), language='python'))"""),
    ]
    nbf.validate(nb)
    target = ROOT / "Q11.ipynb"
    nbf.write(nb, target)
    if execute:
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.validate(nb)
        nbf.write(nb, target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()
    build(execute=not args.no_execute)
