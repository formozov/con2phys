"""Export all merged candidates for one animal, processing channel groups in parallel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import pandas as pd

from save_q3_swr_examples import ROOT, TRIAL_TIMELINE_ROWS, save_examples


def export_group(task):
    recording, area, channel, results, out, threshold, quadratic_diff, trial_timeline = task
    return save_examples(results, out, threshold, recording=recording, all_events=True,
                         by_area=True, brain_area=area, channel=channel, write_manifest=False,
                         quadratic_diff=quadratic_diff, trial_timeline=trial_timeline)


def run(recording='15', threshold=10.0, workers=8, *, quadratic_diff=False, out=None, trial_timeline=False):
    results = ROOT / 'q3_results'
    suffix = '_quadratic_diff' if quadratic_diff else ''
    out = Path(out) if out is not None else results / f'animal_{recording}_all_swr_{threshold:g}sd{suffix}'
    out.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(results / 'all_swr_events.csv', dtype={'recording': str})
    selected = events.loc[(events.recording == str(recording)) & (events.peak_sd > threshold)]
    if selected.empty:
        raise ValueError('No candidates for the selected animal and threshold.')
    tasks = [(str(recording), int(area), int(channel), results, out, threshold, quadratic_diff, trial_timeline)
             for area, channel in selected[['brain_area', 'channel']].drop_duplicates().itertuples(index=False, name=None)]
    print(f'Exporting {len(selected)} detections across {len(tasks)} channel groups with {workers} workers.', flush=True)
    indexes = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(export_group, task) for task in tasks]
        for future in as_completed(futures):
            indexes.append(future.result())
            print(f'Completed {len(indexes)} / {len(tasks)} groups; '
                  f'{sum(len(x) for x in indexes)} images indexed.', flush=True)
    index = pd.concat(indexes, ignore_index=True).sort_values(['brain_area', 'channel', 'peak_s'])
    if set(index.event_id) != set(selected.event_id) or index.event_id.duplicated().any():
        raise ValueError('The image index does not cover every detection exactly once.')
    if not all((out / name).is_file() for name in index.image):
        raise ValueError('An indexed image is missing.')
    index.to_csv(out / 'examples_index.csv', index=False)
    summary = index.groupby('brain_area', as_index=False).agg(
        n_images=('event_id', 'size'), n_channel_groups=('channel', 'nunique'))
    summary.to_csv(out / 'region_summary.csv', index=False)
    config = json.loads((results / 'config.json').read_text(encoding='utf-8'))
    settings = dict(detection=config, recording=str(recording), requested_threshold=threshold,
                    selection='every saved merged detection; no cross-channel deduplication',
                    window_s=1.0, low_filter='order-4 Butterworth low-pass <55 Hz',
                    high_filter=dict(type='order-2 Butterworth band-pass', band_hz=config['band']),
                    filtering='forward-backward on full group averages before cropping',
                    raw_panel='unfiltered source channels and their arithmetic group average',
                    annotation='green = detection interval; dashed line = envelope peak',
                    index_convention='CSV indices zero-based, stops exclusive; image labels one-based',
                    quadratic_difference=(dict(
                        per_sample='Q(t) = sum_i (raw_i(t) - mean_channels(raw(t)))^2',
                        event_sum='sum of Q(t) over [start_sample, stop_sample)',
                        input='original unfiltered channels in the detected channel group',
                        units='squared input-amplitude units',
                        normalization='none; summed across channels and samples, without multiplying by 1/fs',
                        y_limits=[0.0, 1e-7],
                    ) if quadratic_diff else None),
                    trial_timeline=(dict(
                        rows=TRIAL_TIMELINE_ROWS, source='trial_data.csv in the recording input folder',
                        intervals='trial_start->trial_end; trial_start->stim_start; stim_start->outcome; outcome->trial_end',
                        markers='triangles at recorded stim_start and outcome timestamps when visible',
                        durations='actual stimulus and outcome-delivery durations are not supplied',
                        alignment='same zero-origin seconds as LFP; shared x-axis relative to candidate envelope peak',
                    ) if trial_timeline else None),
                    n_images=len(index), workers=workers)
    (out / 'plot_settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    print(summary.to_string(index=False), flush=True)
    print(f'Saved all {len(index)} images to {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', default='15')
    parser.add_argument('--threshold', type=float, default=10.0)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--quadratic-diff', action='store_true')
    parser.add_argument('--trial-timeline', action='store_true')
    parser.add_argument('--out', type=Path)
    options = parser.parse_args()
    run(options.recording, options.threshold, options.workers,
        quadratic_diff=options.quadratic_diff, out=options.out, trial_timeline=options.trial_timeline)
