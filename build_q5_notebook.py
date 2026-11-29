"""Build an executable, self-contained Q5 notebook; optionally execute in-process."""
from pathlib import Path
import argparse
import nbformat as nbf

ROOT = Path(__file__).resolve().parent

INTRO = r'''# Q5. Which brain-area pair has the strongest undirected functional connectivity?

Compare **areas 1-2, 1-3, and 2-3** with multivariate mutual information (MI) from **spikes**, **LFPs**, and **joint spike-LFP population vectors**. Anatomical identities are withheld in the supplied data, so retain the numeric labels.

Run all cells to recompute the answer from the raw data. The implementation is included in this notebook; no local analysis-module import is required. Results, input hashes, quality-control tables, and a figure are saved under `q5_results/`.

The final executed cell reports the measured winner for each representation and whether paired mouse comparisons support it. It also checks whether removing the LFP common mode changes the answer.'''

METHOD = r'''## Estimand and analysis choices

For each pair, estimate $I(\mathbf X_A;\mathbf X_B)$, where each area is represented by a **vector**, rather than averaging neuron-pair MI. This is symmetric: $I(\mathbf X_A;\mathbf X_B)=I(\mathbf X_B;\mathbf X_A)$. It measures simultaneous statistical dependence, without a direction or a causal interpretation. It is not three-area interaction information or conditional MI given the third area.

1. **Aligned observations:** use the verified 500-Hz LFP clock and 20-ms common bins. Spikes must already be in seconds on that clock. Exclude recordings with any out-of-clock spikes rather than guessing a shift. Hash raw inputs and exclude **all members** of any exact three-area LFP duplicate group from a common cohort shared by all modalities. This avoids both duplicate biological replicates and uncertain spike-LFP pairing.
2. **Spike vectors:** retain neurons with at least 100 spikes in the common interval; variance-stabilize 20-ms counts with $\sqrt{n+3/8}$ and Gaussian-smooth with $\sigma=20$ ms. Select five neurons per area without using cross-area dependence. Standardize them and retain three within-area principal components (PCs). An epoch-silent neuron contributes zero centered variance; keep the epoch if three population components remain estimable. Exclude rank-deficient populations rather than forcing a singular MI estimate.
3. **LFP vectors:** select five recorded channels per area. Anti-alias and downsample to 50 Hz, then apply a zero-phase fourth-order 1-20 Hz Butterworth bandpass. Standardize channels and retain three within-area PCs. Channel indices do not establish electrode geometry, so a bipolar or CSD transform is not assumed. A sensitivity subtracts the instantaneous mean of the five selected channels before PCA. That removes one spatial common mode, but does not eliminate volume conduction.
4. **Population matching:** repeat ten independently sampled five-neuron/five-channel subsets. Selection is reused across the whole recording and all area pairs. Fit each area's PCA independently in each complete 60-s epoch; never select features by cross-area MI. Joint vectors concatenate three spike PCs and three LFP PCs. All pairs have the same dimension within a modality. Scores are conditional on this recorded-population representation, not estimates for all neurons in an area.
5. **Multivariate MI:** transform each PC to a normal-score marginal using average ranks and estimate

$$\widehat I_G(A;B)=\frac{\log\det\Sigma_A+\log\det\Sigma_B-\log\det\Sigma_{AB}}{2\log 2}\quad\text{bits}.$$

This Gaussian-copula estimator captures dependence represented by a Gaussian copula and can miss other nonlinear structure; it is not a general nonparametric estimate of all dependence. Smoothing/PCA creates continuous spike summaries; it does not turn raw discrete counts into a formally continuous distribution. Average ranks preserve any remaining ties without arbitrary jitter.

6. **Temporal controls:** compute observed MI and 19 surrogate MIs per epoch, shifting the entire second-area vector together by random offsets between 5 and 55 s. The same shift applies to all spike and LFP features, preserving within-area relationships. Rank by **excess MI = observed MI minus mean shifted MI**, without clipping negative estimates. This is a surrogate-relative effect size, not MI itself and not bits per second. The subtraction controls much finite-sample/autocorrelation bias; it is not a proof of unbiasedness. No IID analytic bias correction is claimed. Circular shifts assume approximate stationarity within epochs and can retain slow/shared task dependence. Surrogates are not independent mice or inferential p-values.
7. **Biological inference:** average subsets within epoch, then epochs within mouse. Require at least 80% of subsets per epoch, at least ten retained epochs, and 80% epoch coverage. Omit 2 s at recording edges and the final incomplete epoch. Compare all three pairs on the same complete mice, weighting each mouse equally. Use 10,000 paired mouse-bootstrap resamples for pointwise 95% CIs and exact two-sided sign-flip tests of mouse differences. These intervals are conditional on the observed recordings and sampled subsets. Holm correction covers **nine primary contrasts** (three pair contrasts in each of three representations); common-mode sensitivity has its own exploratory nine-test family. The sign-flip test assumes independent mice and sign symmetry under the null. A largest mean alone does not establish a uniquely strongest pair.

The LFP result covers **1-20 Hz**, and spike coupling is evaluated at a smoothed 20-ms scale. Joint and single-modality MI have different dimensionalities and should not be compared by their absolute size. Shared inputs, task responses, movement, common references, and volume conduction can all create dependence; there is no artifact-channel metadata or event regression in this analysis. The common-mode sensitivity and raw/null tables help assess these limits.

Estimator reference: [Ince et al. (2017), *A statistical framework for neuroimaging data analysis based on mutual information estimated via a Gaussian copula*](https://doi.org/10.1002/hbm.23471); [authors' implementation and limitations](https://github.com/robince/gcmi).'''


def add_saved_answer(notebook):
    """Put the actual completed result near the top as a readable execution snapshot."""
    import pandas as pd
    answer_path = ROOT / 'q5_results' / 'answer.txt'
    summary_path = ROOT / 'q5_results' / 'summary.csv'
    if not answer_path.exists() or not summary_path.exists():
        return
    summary = pd.read_csv(summary_path)
    primary = summary.loc[summary.variant == 'primary']
    table = ['| Representation | Area pair | Mean excess MI (bits) | 95% CI |',
             '|:--|:--:|--:|:--:|']
    for row in primary.itertuples():
        table.append(f'| {row.modality} | {row.pair} | {row.mean_excess_mi_bits:.4f} | '
                     f'[{row.ci95_low:.4f}, {row.ci95_high:.4f}] |')
    snapshot = ('## Computed answer (saved execution)\n\n' + answer_path.read_text(encoding='utf-8')
                + '\n\n' + '\n'.join(table)
                + '\n\nThis is the saved full-run result with the settings documented below. '
                'After changing settings, use the fresh answer in the final execution cell. '
                'Intervals are pointwise; significance statements use the nine-test Holm family.')
    notebook.cells = [c for c in notebook.cells if not (
        c.cell_type == 'markdown' and c.source.startswith('## Computed answer (saved execution)'))]
    notebook.cells.insert(1, nbf.v4.new_markdown_cell(snapshot))


def build(execute=False):
    notebook = nbf.v4.new_notebook()
    notebook.metadata['kernelspec'] = dict(display_name='con2phys', language='python', name='python3')
    notebook.cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell(METHOD)]
    source = (ROOT / 'q5_analysis.py').read_text(encoding='utf-8')
    for part in source.split('# %% ')[1:]:
        title, code = part.split('\n', 1)
        notebook.cells.extend([nbf.v4.new_markdown_cell('## ' + title.strip()), nbf.v4.new_code_cell(code.strip())])
    notebook.cells.extend([
        nbf.v4.new_markdown_cell('''## Run the analysis and answer Q5

Requirements: NumPy, pandas, SciPy, Matplotlib, threadpoolctl and IPython. Set `DATA` below to the supplied dataset folder. Input files are read only. This cell performs the full analysis, including scientific checks, input auditing, statistics, tables, and a paired-mouse figure. A complete run reads several GB of LFP data and may take several minutes.'''),
        nbf.v4.new_code_cell("settings = Settings()\nresults, recording_qc, answer = run_analysis(DATA, OUT, settings)"),
        nbf.v4.new_markdown_cell('''## How to report the result

Use the executed answer immediately above. Report raw and shifted MI alongside excess MI, the common mouse cohort, the mean differences, and Holm-adjusted p-values. If spikes and LFPs disagree, state that the strongest pair depends on the signal representation. If the maximum is not significantly higher than both alternatives, call it the largest observed mean, with no unique supported winner. Read the common-mode sensitivity before interpreting an LFP-driven ranking as inter-area coupling.''')])
    destination = ROOT / 'Q5.ipynb'
    nbf.write(notebook, destination)
    if execute:
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        import sys
        km = KernelManager(kernel_name='python3')
        km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
        client = NotebookClient(notebook, timeout=None, km=km, resources={'metadata': {'path': str(ROOT)}})
        try:
            client.execute()
            add_saved_answer(notebook)
        finally:
            nbf.write(notebook, destination)
    nbf.validate(notebook)
    print(f'Wrote {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    build(parser.parse_args().execute)
