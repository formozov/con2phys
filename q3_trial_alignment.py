"""Compare recording 15 / area 1 / group 1 candidates with recorded trial times."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'q3_results'
OUT = RESULTS / 'recording_15_area_1_group_1_trials'


def run():
    config = json.loads((RESULTS / 'config.json').read_text(encoding='utf-8'))
    fs = float(config['fs'])
    folder = Path(config['dataset']) / '15'
    if not (folder / 'lfp_1.npy').exists():
        folder = folder / '15'
    trials = pd.read_csv(folder / 'trial_data.csv').rename(columns={'Unnamed: 0': 'trial_id'})
    trials['trial_number'] = np.arange(1, len(trials) + 1)
    markers = ['trial_start', 'stim_start', 'outcome', 'trial_end']
    timing = trials[markers].to_numpy()
    if (not np.isfinite(timing).all() or (np.diff(timing, axis=1) < 0).any()
            or (timing[1:, 0] < timing[:-1, -1]).any()):
        raise ValueError('Trial times must be finite, ordered and nonoverlapping.')
    events = pd.read_csv(RESULTS / 'all_swr_events.csv')
    events = events.loc[(events.recording == 15) & (events.brain_area == 1)
                        & (events.channel == 0)].sort_values('peak_s').copy()
    if events.empty:
        raise ValueError('No saved events for recording 15, area 1, group 1.')
    if config['selected_upper_sd'] != 10 or not (events.upper_sd == 10).all():
        raise ValueError('This analysis expects the saved 10 x SD detections; recount Q3 first.')
    raw = np.load(folder / 'lfp_1.npy', mmap_mode='r')
    duration_s = raw.shape[1] / fs
    if timing.min() < 0 or timing.max() > duration_s:
        raise ValueError('Trial markers are outside the assumed LFP clock.')
    times = events.peak_s.to_numpy()
    idx = np.searchsorted(timing[:, 0], times, side='right') - 1
    safe_idx = np.maximum(idx, 0)
    inside = (idx >= 0) & (times < timing[safe_idx, -1])
    events['trial_id'] = np.where(inside, trials.trial_id.to_numpy()[safe_idx], np.nan)
    events['trial_number'] = np.where(inside, trials.trial_number.to_numpy()[safe_idx], np.nan)
    events['phase'] = 'outside trial'
    for name, start, stop in [('before stimulus', 0, 1), ('stimulus to outcome', 1, 2),
                              ('outcome to trial end', 2, 3)]:
        mask = inside & (times >= timing[safe_idx, start]) & (times < timing[safe_idx, stop])
        events.loc[mask, 'phase'] = name
    for column in markers + ['variable_A', 'variable_B', 'variable_C']:
        events[column] = np.where(inside, trials[column].to_numpy()[safe_idx], np.nan)
    for marker in markers:
        events[f'peak_minus_{marker}_s'] = events.peak_s - events[marker]
    trials['n_candidates'] = (np.searchsorted(times, trials.trial_end, side='left')
                              - np.searchsorted(times, trials.trial_start, side='left'))
    trials['duration_s'] = trials.trial_end - trials.trial_start
    phase_rows = []
    for phase, start, stop in [('before stimulus', 'trial_start', 'stim_start'),
                              ('stimulus to outcome', 'stim_start', 'outcome'),
                              ('outcome to trial end', 'outcome', 'trial_end'),
                              ('outside trial', None, None)]:
        exposure = ((trials[stop] - trials[start]).sum() if start is not None
                    else duration_s - trials.duration_s.sum())
        count = int((events.phase == phase).sum())
        phase_rows.append(dict(phase=phase, n_candidates=count, exposure_s=exposure,
                               candidates_per_minute=count / exposure * 60))
    phases = pd.DataFrame(phase_rows)
    conditions = trials.groupby(['variable_A', 'variable_B', 'variable_C'], as_index=False).agg(
        n_trials=('trial_number', 'size'), n_candidates=('n_candidates', 'sum'),
        exposure_s=('duration_s', 'sum'))
    conditions['candidates_per_minute'] = conditions.n_candidates / conditions.exposure_s * 60
    window_rows = []
    for marker in markers:
        anchors = trials[marker].to_numpy()
        pre = np.searchsorted(times, anchors) - np.searchsorted(times, anchors - .5)
        post = np.searchsorted(times, anchors + .5) - np.searchsorted(times, anchors)
        window_rows.append(dict(marker=marker, window_s=.5,
                                before_count=int(pre.sum()), after_count=int(post.sum()),
                                n_trials=len(trials)))
    windows = pd.DataFrame(window_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [('event_trial_matches', events), ('trial_counts', trials),
                        ('phase_summary', phases), ('condition_summary', conditions),
                        ('marker_window_counts', windows)]:
        table.to_csv(OUT / f'{name}.csv', index=False)

    # All candidates, with no selection of trials based on event presence.
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex='col', layout='constrained')
    bins = np.arange(-1, 1.00001, .05)
    hist_rows = []
    for col, marker in enumerate(['stim_start', 'outcome']):
        anchors = trials[marker].to_numpy()
        if anchors.min() < 1 or anchors.max() + 1 > duration_s:
            raise ValueError('Trial-aligned windows need complete LFP observation.')
        aligned = [times[(times >= anchor - 1) & (times < anchor + 1)] - anchor
                   for anchor in anchors]
        axes[0, col].scatter(np.concatenate(aligned),
                              np.repeat(trials.trial_number.to_numpy(), [len(x) for x in aligned]),
                              s=8, color='black', linewidths=0, label='Candidate peak')
        other = 'outcome' if marker == 'stim_start' else 'stim_start'
        axes[0, col].scatter(trials[other] - trials[marker], trials.trial_number,
                              s=3, color='#a65ab1', alpha=.4, label=f'{other} time')
        axes[0, col].set(title=f'Candidates aligned to {marker}', ylabel='Trial number',
                         ylim=(len(trials) + 1, 0))
        axes[0, col].legend(fontsize=8, loc='upper right')
        counts, _ = np.histogram(np.concatenate(aligned), bins=bins)
        rates = counts / len(trials) / .05
        axes[1, col].stairs(rates, bins, color='#2460a7', fill=True, alpha=.7)
        axes[1, col].set(xlabel=f'Time from {marker} (s)', ylabel='Candidates / second',
                         title='50 ms bins; divided by all 458 trials')
        for ax in axes[:, col]:
            ax.axvline(0, color='#c04a26', ls='--', lw=1)
            ax.set_xlim(-1, 1)
        hist_rows.extend(dict(marker=marker, bin_start_s=a, bin_stop_s=b,
                              n_candidates=int(n), candidates_per_second=float(rate))
                         for a, b, n, rate in zip(bins[:-1], bins[1:], counts, rates))
    fig.suptitle('Recording 15 / area 1 / group 1 | saved peak > 10 x envelope SD candidates\n'
                 'Descriptive timing alignment; stimulus and outcome windows overlap', fontsize=12)
    fig.savefig(OUT / 'trial_aligned_events.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(hist_rows).to_csv(OUT / 'trial_aligned_histograms.csv', index=False)

    example_index = pd.read_csv(RESULTS / 'swr_examples_10sd' / 'examples_index.csv')
    example_id = int(example_index.loc[(example_index.recording == 15)
                     & (example_index.brain_area == 1) & (example_index.channel == 0), 'event_id'].iloc[0])
    example = events.loc[events.event_id == example_id].iloc[0]
    trial = trials.loc[trials.trial_id == example.trial_id].iloc[0]
    first, last = int(example.raw_channel_start), int(example.raw_channel_stop)
    average = raw[first:last].mean(axis=0)
    low = sosfiltfilt(butter(4, 55, btype='lowpass', fs=fs, output='sos'), average)
    high = sosfiltfilt(butter(2, config['band'], btype='bandpass', fs=fs, output='sos'), average)
    a = max(0, int((example.peak_s - 1.2) * fs))
    b = min(average.size, int((example.peak_s + 1.2) * fs))
    x = np.arange(a, b) / fs
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), layout='constrained',
                              gridspec_kw={'height_ratios': [.8, 2, 1.5, 1.5]})
    colors = dict(trial_start='#444444', stim_start='#d17a15', outcome='#8e43ad', trial_end='#287d3c')
    axes[0].broken_barh([(trial.trial_start, trial.stim_start - trial.trial_start)], (.1, .8), facecolors='#eee2c8')
    axes[0].broken_barh([(trial.stim_start, trial.outcome - trial.stim_start)], (.1, .8), facecolors='#dce9f4')
    axes[0].broken_barh([(trial.outcome, trial.trial_end - trial.outcome)], (.1, .8), facecolors='#d3e8d1')
    for marker in markers:
        axes[0].axvline(trial[marker], color=colors[marker])
        axes[0].text(trial[marker], 1.0, marker, rotation=25, fontsize=8)
    for when in times[(times >= trial.trial_start - .3) & (times < trial.trial_end + .3)]:
        axes[0].plot([when, when], [.05, .95], color='#bd2929', lw=1)
    axes[0].set(xlim=(trial.trial_start - .3, trial.trial_end + .3), ylim=(0, 1.6), yticks=[],
                xlabel='Recording time (s); red ticks = detected candidates', title='Whole-trial context')
    axes[1].plot(x, raw[first:last, a:b].T, color='0.65', alpha=.35, lw=.45)
    axes[1].plot(x, average[a:b], color='black', lw=.9)
    axes[1].set_title('Raw channels (gray) and their unfiltered average (black)', fontsize=10)
    axes[2].plot(x, low[a:b], color='#2460a7', lw=.9)
    axes[2].set_title('Low-frequency LFP: <55 Hz', fontsize=10)
    axes[3].plot(x, high[a:b], color='#b52a28', lw=.8)
    axes[3].set_title('High-frequency LFP: 100-225 Hz', fontsize=10)
    for ax in axes[1:]:
        ax.axvspan(example.start_s, example.stop_s, color='#68b36b', alpha=.25)
        ax.axvline(example.peak_s, color='black', ls=':', lw=.8)
        for marker in markers:
            if x[0] <= trial[marker] <= x[-1]:
                ax.axvline(trial[marker], color=colors[marker], ls='--', label=marker)
        ax.set(xlim=(x[0], x[-1]), ylabel='Amplitude\n(input units)')
        ax.grid(alpha=.15)
    axes[1].legend(loc='upper right', fontsize=8)
    axes[3].set_xlabel('Recording time (s)')
    fig.suptitle(f'Recording 15 / area 1 / group 1 | trial {int(trial.trial_number)} '
                 f'(CSV trial ID {int(trial.trial_id)})\n'
                 f'Candidate peak {example.peak_s:.3f} s; '
                 f'{example.peak_minus_stim_start_s:.3f} s after stimulus; '
                 f'{example.peak_minus_outcome_s:.3f} s after outcome', fontsize=12)
    fig.savefig(OUT / 'example_trial_alignment.png', dpi=180)
    plt.close(fig)
    summary = dict(recording=15, brain_area=1, zero_based_group=0,
                   n_candidates=len(events), n_trials=len(trials),
                   trials_with_candidates=int((trials.n_candidates > 0).sum()),
                   example=example.to_dict(),
                   alignment_assumption='Same zero-origin seconds and 500 Hz clock as Q3; no inferred offsets',
                   interpretation='Temporal association only; no causal induction, artifact rejection, or physiological SWR confirmation',
                   condition_labels='variable_A/B/C retained as coded; their experimental meanings are not supplied',
                   windows='Marker-aligned windows can overlap and counts must not be added across markers')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    assert len(events) == int(phases.n_candidates.sum())
    assert int(trials.n_candidates.sum()) == int(inside.sum())
    assert np.isclose(phases.exposure_s.sum(), duration_s)
    print(phases.to_string(index=False))
    print(windows.to_string(index=False))
    print(f'Example: trial {int(trial.trial_number)}, CSV ID {int(trial.trial_id)}')
    print(f'Saved trial alignment to {OUT}', flush=True)


if __name__ == '__main__':
    run()
