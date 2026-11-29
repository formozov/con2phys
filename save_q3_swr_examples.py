"""Save raw, low-frequency and ripple-band views of Q3's saved candidates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt


ROOT = Path(__file__).resolve().parent


def quadratic_channel_difference(channels):
    """At each sample, sum squared deviations of raw channels from their mean.

    Output units are squared input-amplitude units. No channel-count or
    sampling-interval normalization is applied.
    """
    channels = np.asarray(channels, dtype=float)
    if channels.ndim != 2 or channels.shape[0] == 0 or not np.isfinite(channels).all():
        raise ValueError('Provide finite raw channels with shape (channels, samples).')
    deviations = channels - channels.mean(axis=0, keepdims=True)
    return np.sum(deviations ** 2, axis=0)


TRIAL_TIMELINE_ROWS = ['Trial', 'Pre-stimulus', 'Stimulus -> outcome', 'Outcome -> trial end', 'Candidate']


def draw_trial_timeline(ax, trials, peak_s, plot_start_s, plot_stop_s, event_start_s, event_stop_s):
    """Draw measured trial intervals and timestamp-defined phases on a shared ms axis.

    Stimulus/outcome bars describe intervals between recorded markers, not
    measured stimulation or outcome-delivery durations.
    """
    visible = trials.loc[(trials.trial_start < plot_stop_s) & (trials.trial_end > plot_start_s)]
    styles = [('trial_start', 'trial_end', 4, '#c7d1d9'),
              ('trial_start', 'stim_start', 3, '#839fb5'),
              ('stim_start', 'outcome', 2, '#e6a34a'),
              ('outcome', 'trial_end', 1, '#a779bb')]
    for trial in visible.itertuples():
        for start_key, stop_key, y, color in styles:
            left = max(float(getattr(trial, start_key)), plot_start_s)
            right = min(float(getattr(trial, stop_key)), plot_stop_s)
            if right > left:
                ax.broken_barh([((left - peak_s) * 1000, (right - left) * 1000)],
                               (y - .28, .56), facecolors=color)
        left, right = max(trial.trial_start, plot_start_s), min(trial.trial_end, plot_stop_s)
        if right - left >= .08:
            label = f'Trial {int(trial.trial_number)}'
            ax.text(((left + right) / 2 - peak_s) * 1000, 4, label,
                    ha='center', va='center', fontsize=8, clip_on=True)
        for marker, y, color, symbol in [('stim_start', 2, '#b85d00', '>'),
                                          ('outcome', 1, '#76258f', '>')]:
            when = float(getattr(trial, marker))
            if plot_start_s <= when < plot_stop_s:
                ax.scatter((when - peak_s) * 1000, y, color=color, marker=symbol, s=26, zorder=5)
    ax.broken_barh([((event_start_s - peak_s) * 1000, (event_stop_s - event_start_s) * 1000)],
                   (-.28, .56), facecolors='#39934c')
    ax.set(yticks=[4, 3, 2, 1, 0], yticklabels=TRIAL_TIMELINE_ROWS, ylim=(-.65, 4.65), ylabel='Type')
    ax.tick_params(axis='y', labelsize=8)
    title = 'Trial timing: bars = intervals between markers; triangles = recorded stimulus/outcome onsets'
    if visible.empty:
        title += '\nNo trial overlaps this window'
    ax.set_title(title, fontsize=9)
    return visible


def save_examples(results=ROOT / 'q3_results', out=None, threshold=10.0,
                  examples_per_recording_area=1, window_s=1.0, *,
                  recording=None, all_events=False, by_area=False,
                  brain_area=None, channel=None, write_manifest=True,
                  quadratic_diff=False, trial_timeline=False):
    results = Path(results)
    config = json.loads((results / 'config.json').read_text(encoding='utf-8'))
    source_threshold = float(config['selected_upper_sd'])
    if (not np.isfinite(threshold) or threshold < source_threshold
            or not np.isfinite(window_s) or window_s <= 0
            or examples_per_recording_area < 1):
        raise ValueError('Use a finite threshold at least as high as the saved threshold, '
                         'a positive window, and at least one example per recording/area.')
    # A higher threshold requires remerging unmerged candidates in Q3 first.
    if threshold != source_threshold:
        raise ValueError('Set the selected threshold in Q3 and recount before exporting examples.')
    out = Path(out) if out is not None else results / f'swr_examples_{threshold:g}sd'
    out.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(results / 'all_swr_events.csv', dtype={'recording': str})
    events = events.loc[events.peak_sd > threshold].copy()
    if recording is not None:
        events = events.loc[events.recording == str(recording)].copy()
    if brain_area is not None:
        events = events.loc[events.brain_area == brain_area].copy()
    if channel is not None:
        events = events.loc[events.channel == channel].copy()
    if events.empty:
        raise ValueError('No saved detections exceed the requested threshold.')
    if not (events.upper_sd == threshold).all():
        raise ValueError('Saved event thresholds and configuration disagree; rerun Q3.')
    fs = float(config['fs'])
    band = tuple(config['band'])
    low_cutoff = 55.0
    low_sos = butter(4, low_cutoff, btype='lowpass', fs=fs, output='sos')
    high_sos = butter(2, band, btype='bandpass', fs=fs, output='sos')
    if all_events:
        selected = events.sort_values(['recording', 'brain_area', 'channel', 'peak_s'])
    else:
        selected = []
        for _, group in events.groupby(['recording', 'brain_area'], sort=False):
            # Sample central peak-strength quantiles, avoiding selection of extremes.
            ordered = group.sort_values(['peak_sd', 'peak_s', 'channel'])
            n = min(examples_per_recording_area, len(ordered))
            ranks = np.floor((np.arange(n) + .5) * len(ordered) / n).astype(int)
            selected.append(ordered.iloc[ranks])
        selected = pd.concat(selected, ignore_index=True)
    index_rows = []
    for (recording, area), group in selected.groupby(['recording', 'brain_area'], sort=False):
        image_dir = out / f'brain_area_{area}' if by_area else out
        image_dir.mkdir(parents=True, exist_ok=True)
        folder = Path(config['dataset']) / recording
        if not (folder / f'lfp_{area}.npy').exists():
            folder = folder / recording
        input_path = folder / f'lfp_{area}.npy'
        raw = np.load(input_path, mmap_mode='r')
        if trial_timeline:
            trial_file = folder / 'trial_data.csv'
            trials = pd.read_csv(trial_file)
            marker_values = trials[['trial_start', 'stim_start', 'outcome', 'trial_end']].to_numpy(dtype=float)
            if (not np.isfinite(marker_values).all() or (np.diff(marker_values, axis=1) < 0).any()
                    or (marker_values[1:, 0] < marker_values[:-1, 3]).any()
                    or marker_values.min() < 0 or marker_values.max() > raw.shape[1] / fs):
                raise ValueError(f'Invalid or overlapping trial timing: {trial_file}')
            trials['trial_number'] = np.arange(1, len(trials) + 1)
        for channel, channel_events in group.groupby('channel', sort=False):
            first = int(channel_events.iloc[0].raw_channel_start)
            last = int(channel_events.iloc[0].raw_channel_stop)
            if not 0 <= first < last <= raw.shape[0]:
                raise ValueError(f'Invalid saved channel membership: {input_path}')
            average = raw[first:last].mean(axis=0)
            # Filter complete traces, then crop, avoiding filtering a short plot window.
            low = sosfiltfilt(low_sos, average)
            high = sosfiltfilt(high_sos, average)
            for event in channel_events.itertuples():
                start, stop, peak = int(event.start_sample), int(event.stop_sample), int(event.peak_sample)
                if not 0 <= start <= peak < stop <= average.size:
                    raise ValueError(f'Event {event.event_id} is outside the source trace.')
                a = max(0, min(int(np.floor(peak - window_s * fs / 2)), start - int(.1 * fs)))
                b = min(average.size, max(int(np.ceil(peak + window_s * fs / 2)), stop + int(.1 * fs)))
                t = (np.arange(a, b) - peak) / fs * 1000
                metric_values = {}
                if quadratic_diff:
                    quadratic = quadratic_channel_difference(raw[first:last, a:b])
                    event_quadratic = quadratic[start - a:stop - a]
                    metric_values = dict(
                        quadratic_diff_event_sum=float(event_quadratic.sum()),
                        quadratic_diff_event_mean=float(event_quadratic.mean()),
                        quadratic_diff_event_max=float(event_quadratic.max()),
                        quadratic_diff_n_channels=last - first,
                        quadratic_diff_n_event_samples=stop - start,
                    )
                n_panels = 3 + int(quadratic_diff) + int(trial_timeline)
                figure_size = (13, 13) if trial_timeline else ((13, 11) if quadratic_diff else (13, 8))
                fig, axes = plt.subplots(n_panels, 1, figsize=figure_size, sharex=True,
                                         layout=None if all_events else 'constrained')
                if all_events:
                    # Fixed margins avoid repeating the layout solver for bulk exports.
                    if trial_timeline:
                        fig.subplots_adjust(left=.14, right=.98, bottom=.06, top=.89, hspace=.65)
                    elif quadratic_diff:
                        fig.subplots_adjust(left=.10, right=.98, bottom=.07, top=.87, hspace=.65)
                    else:
                        fig.subplots_adjust(left=.10, right=.98, bottom=.09, top=.82, hspace=.42)
                axes[0].plot(t, raw[first:last, a:b].T, color='0.65', alpha=.35, lw=.45)
                axes[0].plot(t, average[a:b], color='black', lw=1, label='Unfiltered channel-group average')
                axes[0].legend(loc='upper right', fontsize=8)
                axes[0].set_title('Raw LFP: gray = individual source channels; black = their arithmetic mean', fontsize=10)
                axes[1].plot(t, low[a:b], color='#2460a7', lw=1)
                axes[1].set_title(f'Low-frequency LFP: low-pass < {low_cutoff:g} Hz, order 4', fontsize=10)
                axes[2].plot(t, high[a:b], color='#b52a28', lw=.9)
                axes[2].set_title(f'High-frequency LFP: {band[0]:g}-{band[1]:g} Hz ripple band, order 2', fontsize=10)
                if quadratic_diff:
                    axes[3].plot(t, quadratic, color='#7a4595', lw=1)
                    axes[3].set_title(
                        'Quadratic difference: Q(t) = sum_channels [raw channel(t) - group mean(t)]^2\n'
                        f'Candidate sum over samples = {metric_values["quadratic_diff_event_sum"]:.4e}; '
                        f'mean = {metric_values["quadratic_diff_event_mean"]:.4e}; '
                        f'{last - first} channels', fontsize=10)
                    axes[3].set_ylim(0.0, 1e-7)
                left, right = (start - peak) / fs * 1000, (stop - peak) / fs * 1000
                for ax in axes:
                    ax.axvspan(left, right, color='#68b36b', alpha=.22)
                    ax.axvline(0, color='0.3', ls='--', lw=.7)
                    ax.set_ylabel('Amplitude\n(input units)')
                    ax.grid(alpha=.15)
                if quadratic_diff:
                    axes[3].set_ylabel('Sum of squares\n(input units squared)')
                visible_trials = None
                if trial_timeline:
                    visible_trials = draw_trial_timeline(
                        axes[-1], trials, event.peak_s, a / fs, b / fs, event.start_s, event.stop_s)
                axes[-1].set(xlabel='Time from candidate envelope peak (ms)', xlim=(t[0], t[-1]))
                fig.suptitle(
                    f'Ripple-band candidate: peak {event.peak_sd:.2f} x envelope SD (criterion > {threshold:g} x SD)\n'
                    f'Recording {recording} | area {area} | averaged group {int(channel) + 1} '
                    f'(raw channels {first + 1}-{last}) | peak {event.peak_s:.3f} s | duration {event.duration_ms:.1f} ms',
                    fontsize=12,
                )
                filename = f'recording_{int(recording):02d}_area_{area}_group_{int(channel) + 1:02d}_event_{int(event.event_id):06d}.png'
                image_metadata = {'FigurePanelCount': str(len(axes))}
                if quadratic_diff:
                    image_metadata['QuadraticDifferenceYLim'] = json.dumps(
                        [float(value) for value in axes[3].get_ylim()])
                if trial_timeline:
                    image_metadata['TrialTimeline'] = json.dumps(dict(
                        rows=TRIAL_TIMELINE_ROWS, time_origin_s=float(event.peak_s),
                        trial_numbers=visible_trials.trial_number.tolist(),
                        phase_bars='intervals between recorded timestamps, not measured stimulus/outcome durations',
                    ))
                fig.savefig(image_dir / filename, dpi=180, pil_kwargs={'compress_level': 3},
                            metadata=image_metadata)
                plt.close(fig)
                row = event._asdict()
                row.pop('Index', None)
                row.update(image=(image_dir / filename).relative_to(out).as_posix(), input_file=str(input_path),
                           plot_start_s=a / fs, plot_stop_s=b / fs)
                row.update(metric_values)
                index_rows.append(row)
                if all_events and len(index_rows) % 50 == 0:
                    print(f'Saved {len(index_rows)} / {len(selected)} images', flush=True)
        print(f'Saved recording {recording}, area {area}', flush=True)
    index = pd.DataFrame(index_rows)
    if not write_manifest:
        return index
    index.to_csv(out / 'examples_index.csv', index=False)
    (out / 'plot_settings.json').write_text(json.dumps(dict(
        detection=config, requested_threshold=threshold,
        examples_per_recording_area=examples_per_recording_area,
        selection=('all saved merged detections in the selected recording(s)' if all_events else
                   'central peak_sd quantiles per recording/area; one example selects the upper median'),
        selected_recordings=selected.recording.unique().tolist(),
        organize_by_area=by_area,
        window_s=window_s, low_filter=dict(type='Butterworth low-pass', cutoff_hz=low_cutoff, order=4),
        high_filter=dict(type='Butterworth band-pass', band_hz=band, order=2),
        filtering='forward-backward on full channel-group average, then crop',
        raw_panel='unfiltered individual source channels and their arithmetic mean; no normalization',
        annotation='green = saved merged candidate interval; dashed line = envelope peak',
        index_convention='CSV channel indices zero-based, stops exclusive; image labels one-based',
        quadratic_difference=(dict(
            per_sample='Q(t) = sum_i (raw_i(t) - mean_channels(raw(t)))^2',
            event_sum='sum of Q(t) over [start_sample, stop_sample)',
            input='original unfiltered channels in the detected channel group',
            units='squared input-amplitude units',
            normalization='none; summed across channels and samples, without multiplying by 1/fs',
            y_limits=[0.0, 1e-7],
        ) if quadratic_diff else None),
        trial_timeline=(dict(
            rows=TRIAL_TIMELINE_ROWS, source='trial_data.csv in each recording input folder',
            intervals='trial_start->trial_end; trial_start->stim_start; stim_start->outcome; outcome->trial_end',
            markers='triangles at recorded stim_start and outcome timestamps when visible',
            durations='actual stimulus and outcome-delivery durations are not supplied',
            alignment='same zero-origin seconds as LFP; shared x-axis relative to candidate envelope peak',
        ) if trial_timeline else None),
        n_images=len(index),
    ), indent=2) + '\n', encoding='utf-8')
    print(f'Saved {len(index)} PNG images to {out.resolve()}', flush=True)
    return index


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'q3_results')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--threshold', type=float, default=10.0)
    parser.add_argument('--per-recording-area', type=int, default=1)
    parser.add_argument('--window', type=float, default=1.0)
    parser.add_argument('--recording', type=str, help='Export only this recording/animal ID.')
    parser.add_argument('--all', dest='all_events', action='store_true', help='Export every saved merged detection.')
    parser.add_argument('--by-area', action='store_true', help='Put images in brain_area_1/2/3 subfolders.')
    parser.add_argument('--quadratic-diff', action='store_true', help='Add a fourth panel with raw-channel squared deviations from the group mean.')
    parser.add_argument('--trial-timeline', action='store_true', help='Add trial phase bars and onset markers on a shared time axis.')
    args = parser.parse_args()
    save_examples(args.results, args.out, args.threshold, args.per_recording_area, args.window,
                  recording=args.recording, all_events=args.all_events, by_area=args.by_area,
                  quadratic_diff=args.quadratic_diff, trial_timeline=args.trial_timeline)
