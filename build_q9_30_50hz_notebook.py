"""Build the self-contained per-channel 30-50 Hz Q9 notebook; optionally execute."""
from pathlib import Path
import argparse
import nbformat as nbf
from nbclient import NotebookClient


def build(execute=False):
    root = Path(__file__).resolve().parent
    source = (root/'q9_30_50hz.py').read_text(encoding='utf-8').split("\nif __name__ == '__main__':")[0]
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb = nbf.v4.new_notebook()
    nb.metadata['kernelspec'] = dict(display_name='Python 3', language='python', name='python3')
    nb.cells = [
        md(r'''# Q9: individual-channel 30-50 Hz spectral slopes

For **every animal, region and individual LFP channel**, fit a straight line:

$$\log_{10} P(f) = \alpha + \beta\log_{10}f,\qquad 30\leq f\leq50\ \mathrm{Hz}.$$

**Beta is the signed slope.** More positive / less negative beta means a flatter spectrum; the positive-exponent convention is $\chi=-\beta$. A flatter spectrum is a candidate for greater relative excitation under [Gao, Peterson & Voytek (2017)](https://inc.ucsd.edu/publications/Gao-NeuroImage2017.pdf), not a calibrated synaptic E/I measurement.

Each channel is fitted separately across its entire recording; channel spectra are never averaged before fitting. Regions keep numeric dataset labels 1, 2 and 3. Channel identifiers are **zero-based** (a separate `channel_number` column is one-based).'''),
        md('''## Spectrum and line-fitting choices

- Sampling: **500 Hz**, inherited from Q9; input arrays must be `(channels, samples)`.
- Welch PSD: **4 s Hann windows, 50% overlap, constant detrending, mean segment averaging**, density scaling. Minimum recording duration: 16 s. This retains Q9's PSD convention; Gao used median STFT spectra and different windows.
- Fit every positive finite PSD bin from **30 through 50 Hz inclusive** (81 bins at 0.25 Hz spacing with these settings). No bandpass, notch, Gaussian peak subtraction or 50 Hz bin removal.
- Primary fit: robust straight-line regression with Tukey bisquare weights (`c=4.685`, MAD scale, statsmodels RLM). This is inspired by Gao's robust regression, not an exact MATLAB `robustfit` reproduction. An **ordinary least-squares line** is also saved for sensitivity comparison. `beta` always denotes the primary robust slope; `beta_ols` denotes OLS.
- Nonfinite, constant and short channels are recorded as exclusions. Nonconverged fits are saved and flagged, but excluded from distribution plots. No beta-sign or R-squared cutoff is applied. Unweighted R-squared can be negative for a robust fit; residuals, weights and OLS diagnostics are exported.

**50 Hz line noise or genuine oscillations can still distort the fit.** The diagnostic comparison and open circles on fit plots show robust downweighting; robust weighting alone does not establish an aperiodic background. Mains bins remain available in the exported spectra and fit points.'''),
        md('''## Configuration and implementation

All analysis functions are embedded below so this notebook can run independently of the companion Python module. Dependencies: NumPy, pandas, SciPy, statsmodels, Matplotlib, threadpoolctl, IPython and a Jupyter Python kernel. Change `DATA`, `OUT` or `CONFIG` below as needed. With `RECOMPUTE=False`, matching per-recording caches are reused only when settings, source metadata, software versions and expected output files match. Set `True` to regenerate all channel fits and images.

The notebook processes recordings sequentially for portability. For faster initial export using the companion module, run `python q9_30_50hz.py --workers 6` from the repository root first, then run the notebook to reuse those results.'''),
        code(source),
        code('''DATA = Path(r'C:\\Users\\Admin\\Documents\\Barcelona_Hackathon\\dataset')
OUT = Path('q9_30_50hz_results')
CONFIG = dict(SETTINGS)
RECOMPUTE = False
BOOTSTRAP_RESAMPLES = 100_000
BOOTSTRAP_SEED = 9
print('Dataset:', DATA.resolve())
print('Results:', OUT.resolve())
print('Fit band:', CONFIG['frequency_low_hz'], '-', CONFIG['frequency_high_hz'], 'Hz')'''),
        md('''## Fit and save every channel

Output structure:
```
q9_30_50hz_results/
  channel_fits.csv                  # every channel, including exclusions
  animal_region_summary.csv         # within-animal channel summaries
  region_summary.csv                # equal-weight animal-median summaries
  settings.json, provenance.json
  animal_15/
    channel_fits.csv, beta_distributions.png
    brain_area_1/
      channel_fits.csv, manifest.json
      channel_000/
        fit.png                     # context spectrum + 30-50 Hz log-log fits
        fit.json                    # coefficients, diagnostics and source path
        fit_points.csv              # bins, predictions, residuals and weights
        spectrum.npz                # full Welch frequency and PSD arrays
```
Excluded channels have `fit.json` with a reason; spectral files and plots are generated for channels with a fit. Every successful channel directory includes both robust and OLS fits.'''),
        code('''channels, animal_region, region_summary = run(DATA, OUT, resume=not RECOMPUTE, settings=CONFIG,
    bootstrap_resamples=BOOTSTRAP_RESAMPLES, bootstrap_seed=BOOTSTRAP_SEED)
from IPython.display import display, Image
display(channels.groupby(['animal', 'brain_area', 'status']).size().rename('n_channels').to_frame())
display(region_summary)
display(animal_region)'''),
        md('''## Distributions across regions and animals

The pooled histograms and empirical cumulative distributions describe **channels**, so animals with more channels contribute more. The per-animal panels and grouped boxplots show the within-animal spread. The final animal-median panel and `region_summary.csv` give each animal one observation per region. Channels from the same animal are not independent biological replicates; these plots are descriptive and do not provide channel-level significance tests.'''),
        code('''for name in ['beta_distributions_by_region.png', 'beta_distributions_by_animal.png',
             'beta_across_animals_and_regions.png', 'fit_diagnostics.png']:
    display(Image(filename=str(OUT/name)))'''),
        md(r'''## Mean beta, animal bootstrap confidence intervals and regional comparisons

First compute the **arithmetic channel mean within each animal and brain region**, using only converged finite robust fits. Then average those animal means with **equal animal weights**. This is a mean-based analysis; the earlier median plots remain descriptive.

$$\bar\beta_{a,r}=\frac{1}{C_{a,r}}\sum_c\beta_{a,r,c},\qquad
\hat\mu_r=\frac{1}{N}\sum_a\bar\beta_{a,r}.$$

Use animals complete in all three regions for every mean and paired comparison. Bootstrap **whole animal rows** jointly across regions, preserving pairing; do not resample channels as independent animals. Regional means and paired differences receive **pointwise 95% percentile bootstrap confidence intervals**, using 100,000 resamples by default (seed 10).

For each of 1-2, 1-3 and 2-3, test the null that the mean paired animal difference is zero with a **two-sided null-centered bootstrap-t**, using 100,000 resamples (seed 9). Subtract the observed mean difference, resample animals, and compare the absolute studentized null statistics with the observed statistic. Approximate Monte Carlo p values use `(exceedances + 1)/(B + 1)`. **Holm correction applies to these three p values**, controlling family-wise error at 0.05; the confidence intervals are pointwise and are not Holm-adjusted.

This inference conditions on the saved fitted slopes and assumes independent, representative animals with nonzero contrast variance. It does not propagate spectral-model uncertainty or establish the E/I interpretation. The tables, exact animal cohort, bootstrap samples, seeds and input hash are saved in `beta_*` CSV/NPZ/JSON files. Change `BOOTSTRAP_RESAMPLES` and `BOOTSTRAP_SEED` in the configuration cell to control resampling.'''),
        code('''mean_summary = pd.read_csv(OUT/'beta_mean_bootstrap_summary.csv')
mean_comparisons = pd.read_csv(OUT/'beta_mean_bootstrap_comparisons.csv')
mean_animals = pd.read_csv(OUT/'beta_animal_region_means.csv')
display(mean_summary)
display(mean_comparisons)
display(mean_animals)
display(Image(filename=str(OUT/'beta_mean_bootstrap.png')))'''),
        md('''## Inspect an individual channel

Choose any animal, numeric region and zero-based channel index below. Its figure shows the full context spectrum, inclusive fit band, robust line, OLS line and low-weight bins. Coefficients are in `fit.json`; per-bin fit values and weights are in `fit_points.csv`.'''),
        code('''valid = channels[channels.status == 'ok']
ANIMAL = int(valid.animal.min())
BRAIN_AREA = int(valid[valid.animal == ANIMAL].brain_area.min())
CHANNEL = int(valid[(valid.animal == ANIMAL) & (valid.brain_area == BRAIN_AREA)].channel.min())
selected = channels[(channels.animal == ANIMAL) & (channels.brain_area == BRAIN_AREA) & (channels.channel == CHANNEL)].iloc[0]
folder = OUT/selected.output_folder
display(pd.Series(json.loads((folder/'fit.json').read_text(encoding='utf-8'))))
if (folder/'fit.png').exists():
    display(Image(filename=str(folder/'fit.png')))
    display(pd.read_csv(folder/'fit_points.csv').head())'''),
        md('''## Interpretation

Compare **signed beta** consistently: higher beta means a flatter spectrum. Do not equate the slope with an absolute E/I ratio. Oscillations, line noise, reference, recording depth, state, geometry and filtering can affect narrow-band slopes, especially across regions. A robust line fits a power-law tendency; it does not explicitly separate periodic and aperiodic power. Check the individual fits and robust-versus-OLS plot before interpreting a region ranking.

This workflow has its own notebook and output folder. Original `Q9.ipynb` and `q9_results/` are preserved. To regenerate the notebook from the maintained analysis source, run `python build_q9_30_50hz_notebook.py`; to run the same analysis directly, use `python q9_30_50hz.py`.'''),
    ]
    path = root/'Q9_30_50Hz_notebook.ipynb'
    nbf.validate(nb)
    nbf.write(nb, path)
    if execute:
        NotebookClient(nb, timeout=7200, kernel_name='python3',
                       resources={'metadata': {'path': str(root)}}).execute()
        nbf.write(nb, path)
    print(f'Created {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    build(parser.parse_args().execute)
