from pathlib import Path
import base64
import io
import contextlib
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import nbformat

path = Path('Q2.ipynb')
nb = nbformat.read(path, as_version=4)

def replace(index, source):
    nb.cells[index].source = source.strip()

replace(0, '''# Q2: NeuroDSP spectra averaged across channels

For each animal and brain region, calculate a Welch PSD separately for every channel, then take the arithmetic mean of the channel PSDs at each frequency, in linear power units. Integrate this mean spectrum from 1 to 100 Hz to obtain one animal-level value per region. All channels receive equal weight; each animal contributes one value to the regional analysis.

Spectral estimation and band-power aggregation use NeuroDSP only. Use the entire recording, with 2-second Hann windows, averaging across windows by their mean and NeuroDSP's default overlap. Save outputs in `q2_results/`.''')
replace(1, '''from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from neurodsp.spectral import compute_spectrum, compute_absolute_power
from IPython.display import display''')
replace(3, '''dataset_folder = Path('C:/Users/Admin/Documents/Barcelona_Hackathon/dataset')
output_dir = Path('q2_results')
output_dir.mkdir(exist_ok=True)
mouse_id = 1
fs = 500  # Hz
band = (1.0, 100.0)
signal_unit = 'a.u.'  # Set to 'µV' only if the input units are confirmed.
power_unit = f'{signal_unit}²'
psd_unit = f'{signal_unit}²/Hz'
colors = ['#0072B2', '#E69F00', '#000000']
lfp_files = [f'lfp_{area}.npy' for area in [1, 2, 3]]
lfp_folder = dataset_folder / str(mouse_id)
if not (lfp_folder / lfp_files[0]).exists():
    lfp_folder = lfp_folder / str(mouse_id)''')
replace(5, '''lfps = [np.load(lfp_folder / fname, mmap_mode='r') for fname in lfp_files]
for area, lfp in enumerate(lfps, start=1):
    print(f'Brain region {area}: {lfp.shape[0]} channels, {lfp.shape[1] / fs:.1f} seconds')''')
replace(6, '''t = np.arange(2 * fs) / fs
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
for area, (ax, lfp) in enumerate(zip(axes, lfps), start=1):
    ax.plot(t, lfp[0, :2 * fs], lw=0.8, color='black')
    ax.set_title(f'Brain region {area}, channel 1')
    ax.set_ylabel(f'LFP ({signal_unit})')
axes[-1].set_xlabel('Time (s)')
sns.despine()
fig.savefig(output_dir / 'lfp_signals_example.png', dpi=150, bbox_inches='tight')
plt.show()''')
replace(7, '''### Channel PSDs and 1–100 Hz integration

`compute_spectrum` estimates each channel's PSD. Average PSDs across channels before integrating or plotting.

NeuroDSP's `compute_absolute_power(..., method='sum')` sums its inputs. To integrate a PSD density, first apply trapezoidal frequency weights in Hz, including the exact 1 and 100 Hz boundaries, then sum with that NeuroDSP function. This gives band power rather than an unscaled sum of PSD bins.''')
replace(8, '''def average_channel_spectra(lfp, fs):
    """Estimate a PSD for every channel, then take their arithmetic mean."""
    if lfp.ndim != 2 or lfp.shape[0] == 0 or lfp.shape[1] < 2:
        raise ValueError('Expected (channels, time) data, with at least 2 samples.')
    channel_psds = []
    reference_freqs = None
    for channel in lfp:
        freqs, psd = compute_spectrum(
            channel, fs, method='welch', avg_type='mean', window='hann',
            nperseg=min(int(2 * fs), lfp.shape[1]),
        )
        if reference_freqs is None:
            reference_freqs = freqs
        elif not np.array_equal(freqs, reference_freqs):
            raise ValueError('Channel PSD frequency grids differ.')
        if not np.all(np.isfinite(psd)):
            raise ValueError('A channel PSD contains non-finite values.')
        channel_psds.append(psd)
    channel_psds = np.stack(channel_psds)
    return reference_freqs, channel_psds, channel_psds.mean(axis=0)


def integrate_spectrum(freqs, mean_psd, band=(1.0, 100.0)):
    """Integrate a PSD over exact band boundaries with NeuroDSP aggregation."""
    low, high = band
    if not (freqs[0] <= low < high <= freqs[-1]):
        raise ValueError('The band must lie within the spectrum.')
    band_freqs = np.r_[low, freqs[(freqs > low) & (freqs < high)], high]
    band_psd = np.interp(band_freqs, freqs, mean_psd)
    widths = np.diff(band_freqs)
    weights = np.r_[widths[0] / 2, (widths[:-1] + widths[1:]) / 2, widths[-1] / 2]
    return float(compute_absolute_power(
        band_freqs, band_psd * weights, band, method='sum',
    ))''')
replace(9, '### Channel-averaged spectra for the example animal')
replace(10, '''spectra = {}
for area, lfp in enumerate(lfps, start=1):
    freqs, channel_psds, mean_psd = average_channel_spectra(lfp, fs)
    spectra[area] = dict(freqs=freqs, channel_psds=channel_psds, mean_psd=mean_psd)''')
replace(11, '''fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
for (area, spectrum), color in zip(spectra.items(), colors):
    freqs, mean_psd = spectrum['freqs'], spectrum['mean_psd']
    positive = freqs > 0
    ax.semilogy(freqs[positive], mean_psd[positive], color=color,
                label=f"Brain region {area} ({len(spectrum['channel_psds'])} channels)")
ax.axvspan(*band, color='grey', alpha=0.1)
ax.set(xlabel='Frequency (Hz)', ylabel=f'Channel-mean PSD ({psd_unit})',
       title=f'Animal {mouse_id}: spectra averaged across channels', xlim=(0, fs / 2))
ax.legend(frameon=False)
sns.despine()
fig.savefig(output_dir / 'example_channel_mean_spectra.png', dpi=150, bbox_inches='tight')
plt.show()''')
replace(12, '''example_band_power = pd.DataFrame([
    dict(num_rec=str(mouse_id), brain_area=area, method='neurodsp',
         n_channels=len(s['channel_psds']),
         power_1_100_Hz=integrate_spectrum(s['freqs'], s['mean_psd'], band))
    for area, s in spectra.items()
])
display(example_band_power)''')
replace(13, '''### Calculate for all animals

Each curve is a channel-mean PSD for one animal and region. Integrate this same mean spectrum for the animal-level analysis. Save the channel PSDs and animal-level values for inspection.''')
replace(15, 'all_lfps = load_lfps(dataset_folder)')
replace(16, '''all_spectra = {}
power_rows = []
spectrum_rows = []
for rec, areas in all_lfps.items():
    all_spectra[rec] = {}
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for (area, lfp), color in zip(sorted(areas.items()), colors):
        if str(rec) == str(mouse_id):
            result = spectra[area]
            freqs, channel_psds, mean_psd = (
                result['freqs'], result['channel_psds'], result['mean_psd']
            )
        else:
            freqs, channel_psds, mean_psd = average_channel_spectra(lfp, fs)
        all_spectra[rec][area] = dict(
            freqs=freqs, channel_psds=channel_psds, mean_psd=mean_psd,
        )
        power_rows.append(dict(
            num_rec=rec, brain_area=area, method='neurodsp',
            n_channels=len(channel_psds),
            power_1_100_Hz=integrate_spectrum(freqs, mean_psd, band),
        ))
        spectrum_rows.extend(dict(
            num_rec=rec, brain_area=area, frequency_Hz=float(f), mean_channel_psd=float(p),
        ) for f, p in zip(freqs, mean_psd))
        np.savez_compressed(
            output_dir / f'animal_{rec}_region_{area}_channel_spectra.npz',
            freqs=freqs, channel_psds=channel_psds, mean_psd=mean_psd,
        )
        positive = freqs > 0
        ax.semilogy(freqs[positive], mean_psd[positive], color=color,
                    label=f'Brain region {area} ({len(channel_psds)} channels)')
        pd.DataFrame(power_rows).to_csv(
            output_dir / 'neurodsp_band_power_by_recording.csv', index=False,
        )
    ax.axvspan(*band, color='grey', alpha=0.1)
    ax.set(xlabel='Frequency (Hz)', ylabel=f'Channel-mean PSD ({psd_unit})',
           title=f'Animal {rec}: spectra averaged across channels', xlim=(0, fs / 2))
    ax.legend(frameon=False)
    sns.despine()
    fig.savefig(output_dir / f'animal_{rec}_channel_mean_spectra.png',
                dpi=120, bbox_inches='tight')
    plt.show()
    print(f'Completed animal {rec}', flush=True)

band_power = pd.DataFrame(power_rows)
pd.DataFrame(spectrum_rows).to_csv(output_dir / 'neurodsp_channel_mean_spectra.csv', index=False)
display(band_power)''')
replace(17, '''# Faint curves: individual animals. Bold curves: mean with equal animal weights.
region_order = sorted(band_power['brain_area'].unique())
mean_spectra = {}
fig, axes = plt.subplots(1, len(region_order), figsize=(15, 4), sharex=True, sharey=True,
                         constrained_layout=True, squeeze=False)
for ax, area, color in zip(axes[0], region_order, colors):
    spectra_list = [recording[area] for recording in all_spectra.values()]
    lower = max(s['freqs'][0] for s in spectra_list)
    upper = min(s['freqs'][-1] for s in spectra_list)
    reference_freqs = spectra_list[0]['freqs']
    freqs = reference_freqs[(reference_freqs >= lower) & (reference_freqs <= upper)]
    animal_psds = np.stack([
        np.interp(freqs, s['freqs'], s['mean_psd']) for s in spectra_list
    ])
    positive = freqs > 0
    for psd in animal_psds:
        ax.semilogy(freqs[positive], psd[positive], color=color, alpha=0.2, lw=0.8)
    mean_psd = animal_psds.mean(axis=0)
    mean_spectra[area] = (freqs, mean_psd)
    ax.semilogy(freqs[positive], mean_psd[positive], color=color, lw=2.5,
                label=f'Mean across animals (n={len(animal_psds)})')
    ax.axvspan(*band, color='grey', alpha=0.1)
    ax.set(title=f'Brain region {area}', xlabel='Frequency (Hz)', xlim=(0, fs / 2))
    ax.legend(frameon=False, fontsize=8)
axes[0, 0].set_ylabel(f'Channel-mean PSD ({psd_unit})')
fig.suptitle('NeuroDSP spectra: average channels within each animal first')
sns.despine()
fig.savefig(output_dir / 'neurodsp_channel_mean_spectra.png', dpi=180, bbox_inches='tight')
plt.show()''')
replace(18, '''from scipy.stats import t

neurodsp_power = band_power.loc[band_power['method'] == 'neurodsp'].copy()
band_power_stats = neurodsp_power.groupby('brain_area')['power_1_100_Hz'].agg(
    mean_power='mean', std_power='std', n_animals='count',
).reset_index()
margin = (t.ppf(0.975, band_power_stats['n_animals'] - 1)
          * band_power_stats['std_power'] / np.sqrt(band_power_stats['n_animals']))
band_power_stats['CI95_lower'] = band_power_stats['mean_power'] - margin
band_power_stats['CI95_upper'] = band_power_stats['mean_power'] + margin
band_power_stats.to_csv(output_dir / 'neurodsp_band_power_stats.csv', index=False)
display(band_power_stats)''')
replace(19, '''### Distribution of animal-level channel means

Each dot is one animal's 1–100 Hz band power, integrated from its mean across channel PSDs. Equivalently, this is the arithmetic mean of that animal's channel band powers, because integration and arithmetic averaging commute. Violins show the distribution across animals; black diamonds and bars show the animal-level mean and 95% t confidence interval. Channels are not treated as independent animals.''')
replace(20, '''region_order = sorted(neurodsp_power['brain_area'].unique())
region_values = [
    neurodsp_power.loc[neurodsp_power['brain_area'] == area, 'power_1_100_Hz'].to_numpy()
    for area in region_order
]
rng = np.random.default_rng(2)
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
for position, (values, color) in enumerate(zip(region_values, colors)):
    if len(values) > 1 and np.ptp(values) > 0:
        violin = ax.violinplot([values], positions=[position], widths=0.7, showextrema=False)
        for body in violin['bodies']:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.16)
    ax.scatter(position + rng.uniform(-0.16, 0.16, len(values)), values,
               s=45, alpha=0.8, color=color, edgecolors='white', linewidths=0.5,
               label='Individual animal' if position == 0 else None, zorder=3)
summary = band_power_stats.set_index('brain_area').loc[region_order]
means = summary['mean_power'].to_numpy()
errors = np.vstack([means - summary['CI95_lower'], summary['CI95_upper'] - means])
ax.errorbar(np.arange(len(region_order)), means, yerr=errors, fmt='D', color='black',
            markersize=6, capsize=5, linewidth=1.8, label='Mean and 95% CI', zorder=4)
ax.set_xticks(np.arange(len(region_order)), [
    f"Brain region {area}\\n(n={int(summary.loc[area, 'n_animals'])})" for area in region_order
])
ax.set(xlabel='Brain region', ylabel=f'Channel-mean 1–100 Hz power ({power_unit})',
       title='NeuroDSP: distribution of animal-level channel means', ylim=(0, None))
ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax.grid(axis='y', alpha=0.2)
sns.despine()
ax.legend(frameon=False)
fig.savefig(output_dir / 'neurodsp_band_power_by_region.png', dpi=180, bbox_inches='tight')
plt.show()''')
replace(21, '''### Regional comparison

The next cell ranks the newly computed regional means. Confidence intervals describe variation across animals; this descriptive ranking is not a paired significance test.''')
nb.cells = nb.cells[:22]
nb.cells.append(nbformat.v4.new_code_cell('''ranking = band_power_stats.sort_values('mean_power', ascending=False)
print('Regions ranked by mean channel-averaged 1–100 Hz power:')
for row in ranking.itertuples(index=False):
    print(f'Brain region {row.brain_area}: {row.mean_power:.6g} {power_unit} '
          f'(n={row.n_animals}, 95% CI {row.CI95_lower:.6g}–{row.CI95_upper:.6g})')''', id='channel-mean-ranking'))
for cell in nb.cells:
    if cell.cell_type == 'code':
        cell.outputs = []
        cell.execution_count = None
        compile(cell.source, f'Q2:{cell.id}', 'exec')
nbformat.validate(nb)
nbformat.write(nb, path)
print('Updated notebook. Checking channel-first estimation and integration.', flush=True)

# Check the scientific operations before the full recording pass.
check = {}
exec(nb.cells[1].source, check)
exec(nb.cells[8].source, check)
time = np.arange(5000) / 500
wave = np.sin(2 * np.pi * 10 * time)
freqs, channels, averaged = check['average_channel_spectra'](np.stack([wave, -wave]), 500)
np.testing.assert_allclose(averaged, channels.mean(axis=0))
np.testing.assert_allclose(channels[0], channels[1])
assert check['integrate_spectrum'](freqs, averaged) > 0.4
for grid in (np.arange(0, 251, 0.5), np.array([0., 0.7, 2.3, 50., 101., 250.])):
    np.testing.assert_allclose(check['integrate_spectrum'](grid, np.full(len(grid), 2.)), 198.)
np.testing.assert_allclose(
    check['integrate_spectrum'](freqs, averaged),
    np.mean([check['integrate_spectrum'](freqs, psd) for psd in channels]),
)
print('Scientific checks passed, including opposite-polarity channels and exact band integration.', flush=True)

# Execute in this process and capture normal notebook outputs without a separate kernel.
namespace = {'__name__': '__main__'}
active_cell = None
original_show = plt.show

def capture_show(*args, **kwargs):
    for number in plt.get_fignums():
        fig = plt.figure(number)
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        active_cell.outputs.append(nbformat.v4.new_output('display_data', data={
            'image/png': base64.b64encode(buffer.getvalue()).decode('ascii'),
            'text/plain': repr(fig),
        }))
        plt.close(fig)

def capture_display(*objects, **kwargs):
    for obj in objects:
        data = {'text/plain': repr(obj)}
        if hasattr(obj, '_repr_html_'):
            html = obj._repr_html_()
            if html is not None:
                data['text/html'] = html
        active_cell.outputs.append(nbformat.v4.new_output('display_data', data=data))

plt.show = capture_show
try:
    count = 0
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != 'code':
            continue
        active_cell = cell
        count += 1
        cell.execution_count = count
        print(f'Executing cell {index}', flush=True)
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                exec(compile(cell.source, f'Q2:{cell.id}', 'exec'), namespace)
                namespace['display'] = capture_display
        except Exception:
            cell.outputs.append(nbformat.v4.new_output(
                'error', ename='ExecutionError', evalue=traceback.format_exc(), traceback=traceback.format_exc().splitlines(),
            ))
            raise
        finally:
            if buffer.getvalue():
                cell.outputs.append(nbformat.v4.new_output('stream', name='stdout', text=buffer.getvalue()))
                print(buffer.getvalue(), end='', flush=True)
            nbformat.write(nb, path)
    data = namespace['band_power']
    assert len(data) == 54 and data.groupby('brain_area').size().tolist() == [18, 18, 18]
    assert data['method'].eq('neurodsp').all()
    assert not data.duplicated(['num_rec', 'brain_area']).any()
    for rec, regions in namespace['all_spectra'].items():
        for area, spectrum in regions.items():
            np.testing.assert_allclose(spectrum['mean_psd'], spectrum['channel_psds'].mean(axis=0))
            channel_powers = [namespace['integrate_spectrum'](spectrum['freqs'], psd)
                              for psd in spectrum['channel_psds']]
            value = data.loc[(data['num_rec'] == rec) & (data['brain_area'] == area), 'power_1_100_Hz'].item()
            np.testing.assert_allclose(value, np.mean(channel_powers), rtol=1e-12)
    nbformat.validate(nb)
    print('VERIFIED: 54 animal/region values, 18 animals per region; each equals mean channel band power.', flush=True)
finally:
    plt.show = original_show
