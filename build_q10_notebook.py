"""Create and execute Q10.ipynb against the supplied computed results."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent


def build(execute=True):
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = dict(display_name="Python 3", language="python", name="python3")
    nb.cells = [
        md(r"""# Q10: Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

**Primary:** Calculate each neuron's across-trial spike-count autocorrelation, pool within area, and fit an exponential decay to obtain the area-specific $\tau$.

**Secondary:** Learn leading PCA components from training baseline trials and characterize their autocorrelation decay on held-out trials. Compare their area ordering with the classical ordering.

This notebook contains the computed answer, uncertainty, fit diagnostics, sensitivity analyses and report. Area IDs 1-3 are anonymized. Baseline is the final 500 ms before stimulus onset, wholly within the trial foreperiod. The classical method follows the general approach of [Murray et al. (2014)](https://doi.org/10.1038/nn.3862), with dataset-specific baseline and QC choices explained below."""),
        md("""## Configuration and reproduction

Run from the repository root with `q10_analysis.py` beside this notebook. Supplied results can be viewed without raw data. Set `RECOMPUTE = True` to recompute both methods and all sensitivity analyses from raw files. Set `DATA` if the external dataset has moved; use a fresh `OUT` directory to preserve a previous run. All raw inputs and prior-question outputs are read only. See the final cell for the complete analysis source."""),
        code("""from pathlib import Path
import importlib
import re
import pandas as pd
from IPython.display import display, Markdown, Image, Code
import q10_analysis as analysis
importlib.reload(analysis)

RECOMPUTE = False
DATA = analysis.DATA  # Path(r'path/to/dataset')
OUT = analysis.OUT
if RECOMPUTE or not (OUT / 'report.md').exists():
    analysis.main(data=DATA, out=OUT)

summary = pd.read_csv(OUT / 'area_summary.csv')
paired = pd.read_csv(OUT / 'paired_comparisons.csv')
fits = pd.read_csv(OUT / 'recording_fits.csv')
qc = pd.read_csv(OUT / 'recording_qc.csv')
report = (OUT / 'report.md').read_text(encoding='utf-8')
print('Computed results:', OUT)
print('Mice:', qc.mouse.nunique(), '| recorded units:', qc.n_units.sum(), '| eligible:', qc.n_eligible.sum())
display(Markdown(report.split('## Quantitative answer')[0]))"""),
        md(r"""## Primary: classical intrinsic timescale

For neuron $n$, baseline trial $r$, and 50-ms bin $i$, let $N_{n,r,i}$ be its count. Compute

$$R_n(i,j)=\operatorname{corr}_r(N_{n,r,i},N_{n,r,j}),\qquad R_n(k)=\langle R_n(i,i+k)\rangle_i.$$

The mean and variance are specific to each time bin, removing the average trial-aligned firing profile. Average each neuron's lag curve within area, then fit

$$\bar R_a(t)=A_a\exp(-t/\tau_a)+C_a,\qquad t=50,100,\ldots,400\;\mathrm{ms}.$$

Every eligible neuron receives equal weight, regardless of firing rate or fit quality. This is not the ACF of summed spikes or an average of single-neuron fitted taus. Zero lag is excluded. Eligibility: baseline rate ≥1 Hz, ≥50 spikes, nonzero across-trial variance in every bin. Fit QC: ≥5 lags, R²≥0.5, positive amplitude, reasonable correlation parameters, no tau boundary. Whole-mouse paired bootstrapping refits the pooled decay in each draw; the valid-draw fraction accompanies every interval."""),
        code("""primary = summary[summary.variant == 'primary']
display(primary[primary.method == 'classical'][['brain_area','tau_ms','ci_low_ms','ci_high_ms','r2','reason','bootstrap_valid_fraction']])
display(qc.groupby('brain_area').agg(mice=('mouse','nunique'), recorded_units=('n_units','sum'), eligible_units=('n_eligible','sum'), min_trials=('n_trials','min'), max_trials=('n_trials','max')))
trial_qc = pd.read_csv(OUT / 'trial_qc.csv')
display(trial_qc.groupby(['window_s','status']).size().rename('trial_rows').to_frame())
display(Image(filename=str(OUT / 'autocorrelation_fits.png')))"""),
        md(r"""## Secondary: PCA population timescales

Use the same eligible neurons and baseline bins. Split trials into equal training and held-out sets (same split across areas). Subtract training-derived bin-specific mean counts and divide by each neuron's training residual SD. PCA is fitted separately per mouse and area on training residuals; no temporal smoothing is used.

Project held-out counts onto the top three training loadings, calculate score ACFs across held-out trials, and fit their positive-lag decay. **PC1** is the prespecified population comparison. **PCA_top3** fits an ACF formed from PC1-3 with training explained-variance weights. It does not average their fitted taus. Area-level PCA curves weight mice equally. PCA tests collective, high-variance modes, so matching the classical hierarchy is an empirical question."""),
        code("""display(primary[primary.method.isin(['PCA_PC1','PCA_top3'])][['method','brain_area','tau_ms','ci_low_ms','ci_high_ms','r2','reason','bootstrap_valid_fraction']])
pcs = pd.read_csv(OUT / 'pc_fits.csv')
display(pcs[pcs.variant == 'primary'].groupby(['brain_area','pc']).agg(mean_variance_explained=('explained_variance_ratio','mean'), accepted_fits=('accepted','sum'), total_fits=('accepted','size')))
display(Image(filename=str(OUT / 'pca_components.png')))
display(Image(filename=str(OUT / 'timescale_comparison.png')))"""),
        md("""## Ordering, paired uncertainty and robustness

Compare area ordering only when all three area fits are usable. Paired mouse bootstrap draws retain simultaneous recordings together. The three classical area contrasts receive approximate familywise 95% intervals using Bonferroni percentile tails; a uniquely shortest area requires separation from both competitors. CIs conditional on successful fits are suppressed when fewer than 80% of draws pass QC. Sensitivity analyses are exploratory.

Checks include 25-ms bins, 1-s baselines, a 100-ms fit start, equal-mouse classical pooling, PCA without neuron scaling, and PCA with five sampled neurons per area. An aligned-cohort check repeats equal-mouse classical pooling on the common PCA mice. The 1-s analysis and matched-neuron analysis can select different cohorts; sample sizes are retained in the exports."""),
        code("""display(paired[(paired.variant == 'primary') & paired.method.isin(['classical','PCA_PC1','PCA_top3'])])
display(pd.read_csv(OUT / 'area_orderings.csv'))
display(fits[fits.variant == 'primary'].groupby(['method','brain_area','reason']).size().rename('mouse_fits').to_frame())
display(pd.read_csv(OUT / 'ordering_agreement.csv'))"""),
        md("""## Full report

The standalone version is `q10_results/report.md`. Read the quantitative result alongside fit quality, bootstrap reliability, method agreement and limitations. Uncertain separation does not show that areas have equal timescales."""),
        code("""# Figures are embedded above; remove their relative paths from this report view.
display(Markdown(re.sub(r'^!\\[.*?\\]\\(.*?\\)\\s*$', '', report, flags=re.MULTILINE)))"""),
        md("""## Reproducible implementation and provenance

`unit_acf.csv` retains primary neuron curves. `recording_acf.csv` and `pooled_acf.csv` retain both methods and sensitivity curves; fit, trial, unit and input-manifest tables preserve diagnostic details. No unvalidated anatomical names or mechanistic interpretation are inferred from an area ranking."""),
        code("""import json
display(json.loads((OUT / 'provenance.json').read_text(encoding='utf-8')))
display(Code(filename=str(Path(analysis.__file__)), language='python'))"""),
    ]
    path = ROOT / "Q10.ipynb"
    nbf.write(nb, path)
    if execute:
        NotebookClient(nb, timeout=1200, kernel_name="python3",
                       resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.write(nb, path)
    print(f"Created {'and executed ' if execute else ''}{path.name}")


if __name__ == "__main__":
    build()
