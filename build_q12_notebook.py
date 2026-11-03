"""Build and execute Q12.ipynb with saved numerical results and the full report."""
from pathlib import Path
import argparse
import sys
import nbformat as nbf
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parent


def build(execute=True):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3 (con2phys)", language="python", name="python3")
    nb.cells = [
        md("""# Q12: During which trial segment is variable C best decoded?

Compare spike-based decoding across **trial start to stimulus**, **stimulus to outcome**, and **outcome to trial end**, excluding inter-trial intervals. This notebook contains the computed answer, figures, mouse-level uncertainty, paired segment tests, controls, QC and the full report.

**Target scope:** C=0 versus C=2 on valid trials with every phase at most 30 s, following the timing cap used in Q11. All 29 rare C=1 trials have approximately 60-s stimulus-to-outcome intervals and are excluded by this rule. The reported answer therefore does not cover C=1."""),
        md("""## Load or reproduce

The executed outputs can be read immediately. To rerun saved-result displays, keep `q12_results/` and the Python modules beside this notebook. To repeat the raw-data analysis, set `RECOMPUTE=True` and adjust `DATA`. Set `OUT` to a fresh directory to preserve an earlier run. Raw data and previous question outputs are read only."""),
        code("""from pathlib import Path
import importlib
import json
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image
import q12_analysis as analysis
importlib.reload(analysis)

RECOMPUTE = False
DATA = analysis.DATA
OUT = analysis.OUT
if RECOMPUTE or not (OUT / 'report.md').exists():
    analysis.main(DATA, OUT)

summary = pd.read_csv(OUT / 'segment_summary.csv')
paired = pd.read_csv(OUT / 'paired_comparisons.csv')
per_mouse = pd.read_csv(OUT / 'per_mouse_scores.csv')
recordings = pd.read_csv(OUT / 'recording_qc.csv')
trials = pd.read_csv(OUT / 'trial_qc.csv')
selections = pd.read_csv(OUT / 'fold_selections.csv')
report = (OUT / 'report.md').read_text(encoding='utf-8')
display(Markdown(report.split('## Primary results')[0]))"""),
        md("""## Segment comparison

Primary features are four relative-time bins of square-root firing rates from all recorded neurons. Each mouse uses identical trials and neurons for all three segments. Logistic regression has fixed regularization, balanced class weights and training-only scaling. Five chronological held-out blocks, with adjacent-trial purging, provide out-of-fold predictions. Balanced accuracy averages recall of C=0 and C=2; chance is 50%."""),
        code("""display(Image(filename=str(OUT / 'segment_decoding.png')))
primary_summary = summary.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units'")
display(primary_summary[['segment','metric','n_mice','estimate','ci_low','ci_high']])
primary_mouse = per_mouse.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units'")
display(primary_mouse.pivot(index='mouse', columns='segment', values='balanced_accuracy'))
display(paired.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and metric == 'balanced_accuracy'"))"""),
        md("""## Select a segment without using its test labels

Three inner blocked validation folds choose a segment within each outer training set. `nested_selected` evaluates this procedure on untouched outer trials. Fixed-segment comparisons answer the phase question; selecting the highest outer score and reporting it as an unbiased selected-decoder score would be optimistic. The three primary paired contrasts use exact mouse-level sign flips and Holm correction. Confidence intervals resample paired mouse rows 10,000 times, conditional on the fitted procedure."""),
        code("""primary_selection = selections.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units' and selected == True")
display(pd.crosstab(primary_selection.mouse, primary_selection.segment).reindex(columns=analysis.PHASES, fill_value=0))
display(primary_summary.query("segment == 'nested_selected'"))"""),
        md("""## Exposure, timing and decoder controls

The first 50 ms of each segment provides equal neural exposure, on a common eligible trial set. Mean-rate features use one bin per phase. Duration-only decoding uses each phase's log duration without spikes. Shrinkage LDA tests another linear decoder. One shuffle within chronological outer blocks preserves block class counts; this is a diagnostic, not a formal permutation test. All controls use the same blocked evaluation and inner segment selection."""),
        code("""display(summary.query("population == 'all_units' and metric == 'balanced_accuracy'")
        .pivot_table(index=['variant','method'], columns='segment', values='estimate'))
display(recordings[['mouse','n_trials','n_C0','n_C2','n_fixed_trials','n_fixed_C0','n_fixed_C2']])
display(Image(filename=str(OUT / 'per_area_decoding.png')))
display(summary.query("population != 'all_units' and metric == 'balanced_accuracy'"))"""),
        md("""## Trial QC, durations and category coverage

QC depends on events and C labels, independently of A and B. The source row of every retained or rejected trial is recorded. The C=1 rows remain visible below. Per-phase durations and the A/B/C contingency table help identify task-timing and label associations; these do not identify information unique to C."""),
        code("""display(recordings)
display(trials.groupby(['mouse','status']).size().unstack(fill_value=0))
display(pd.crosstab(trials.variable_C, trials.status))
rare = pd.read_csv(OUT / 'rare_C1_trials.csv')
display(rare)
durations = pd.read_csv(OUT / 'trial_durations.csv')
display(durations.groupby('variable_C')[list(analysis.PHASES)].agg(['median','min','max']))
contingencies = pd.read_csv(OUT / 'label_contingencies.csv')
display(contingencies.groupby(['variable_A','variable_B','variable_C'], dropna=False).n_trials.sum().unstack(fill_value=0))"""),
        md("""## Complete report

The standalone version, including figure links, is `q12_results/report.md`."""),
        code("""display(Markdown(chr(10).join(line for line in report.splitlines() if not line.startswith('!['))))"""),
        md("""## Reproducibility and prediction audit

Source settings and hashes are recorded below. Full held-out predictions for every segment, variant and method are in `held_out_predictions.csv`; `target_C` contains shuffled labels for the shuffled-label diagnostic. Positive margins predict C=2. `test_q12_analysis.py` checks C-specific QC, known segment recovery for both decoders, isolation of outer test labels and features, silent neurons, and exact paired inference. The reused interval extractor and split rules are covered by `test_q11_analysis.py`.

Method references: [balanced accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html), [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)."""),
        code("""display(json.loads((OUT / 'configuration.json').read_text(encoding='utf-8')))
display(pd.read_csv(OUT / 'input_manifest.csv'))
predictions = pd.read_csv(OUT / 'held_out_predictions.csv')
display(predictions.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units'").head(12))
# Every trial must have exactly one held-out prediction per segment and job.
assert not predictions.duplicated(['mouse','variant','method','population','segment','trial_row']).any()
assert np.isfinite(predictions.margin_C2).all()
assert set(predictions.target_C.unique()) == {0, 2}
assert len(primary_selection) == 5 * recordings.mouse.nunique()
primary_predictions = predictions.query("variant == 'full_phase' and method == 'logistic' and population == 'all_units'")
saved_scores = primary_mouse.set_index(['mouse','segment'])
for (mouse, segment), group in primary_predictions.groupby(['mouse','segment']):
    recomputed = analysis.score(group.target_C.eq(2).to_numpy(int), group.margin_C2.to_numpy())
    for metric, value in recomputed.items():
        assert np.isclose(value, saved_scores.loc[(mouse, segment), metric])
wide_predictions = primary_predictions.pivot(index=['mouse','fold','trial_row'], columns='segment', values='margin_C2')
assert not wide_predictions.isna().any().any()
for selected in primary_selection.itertuples():
    block = wide_predictions.loc[(selected.mouse, selected.fold)]
    assert np.allclose(block['nested_selected'], block[selected.segment])
print('Prediction audit passed.')"""),
    ]
    nbf.validate(nb)
    target = ROOT / "Q12.ipynb"
    nbf.write(nb, target)
    if execute:
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv[0] = sys.executable
        NotebookClient(nb, km=manager, timeout=1800,
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.validate(nb)
        nbf.write(nb, target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-execute", action="store_true")
    args = parser.parse_args()
    build(execute=not args.no_execute)
