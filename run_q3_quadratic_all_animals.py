"""Run the animal-15 quadratic criterion and matching exports for every animal."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import time
import traceback

import pandas as pd

from save_q3_quadratic_criterium import (
    RESULTS, detect_all, export_plots, load_trial_table, output_directory,
    plot_overview, preserve_legacy, recording_directory, select_plot_candidates,
)
from plot_q3_quadratic_timeline import run as plot_timelines


@contextmanager
def example_export_lock(out):
    """Coordinate resumable exporters; the OS releases this lock after a crash."""
    with (Path(out) / 'examples.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        if os.name == 'nt':
            import msvcrt
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def plot_cohort_summary(summary_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    summary_dir = Path(summary_dir)
    regions = pd.read_csv(summary_dir / 'region_summary.csv')
    animals = sorted(regions.recording.unique())
    positions = np.arange(len(animals))
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, layout='constrained')
    for area, color in ((1, '#2460a7'), (2, '#c36c27'), (3, '#38844d')):
        data = regions.loc[regions.brain_area == area].set_index('recording').reindex(animals)
        offset = (area - 2) * .25
        axes[0].bar(positions + offset, data.n_candidates, width=.24, color=color, label=f'Area {area}')
        axes[1].bar(positions + offset, data.candidate_rate_per_group_hz, width=.24, color=color)
    axes[0].set(ylabel='Candidate count\n(summed across groups)', title='All detections, including repeat detections across channel groups')
    axes[0].legend(ncol=3, frameon=False)
    axes[1].set(ylabel='Candidates / second / group', xlabel='Animal',
                xticks=positions, xticklabels=animals,
                title='Total count divided by recording duration and number of channel groups')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f'Q3: the same filtered quadratic-difference criterion in {len(animals)} animals\n100-225 Hz Q; threshold 1e-8; at least 4 positive peaks in 50 ms', fontsize=13)
    fig.savefig(summary_dir / 'candidate_summary.png', dpi=170)
    fig.savefig(summary_dir / 'candidate_summary.pdf')
    plt.close(fig)


def validate_detection(recording):
    out = output_directory(recording)
    settings = json.loads((out / 'detection_settings.json').read_text())
    if (settings['recording'] != recording or settings['fs'] != 500
            or settings['quadratic_filter']['band_hz'] != [100.0, 225.0]
            or settings['quadratic_filter']['order'] != 2
            or not settings['quadratic_filter']['signed']
            or settings['quadratic_filter']['rectified']
            or settings['group_size'] != 10 or settings['threshold'] != 1e-8
            or settings['min_peaks'] != 4 or settings['verification_window_ms'] != 50
            or settings['old_10sd_gate_used']):
        raise ValueError(f'Animal {recording}: incompatible saved detector settings.')
    events = pd.read_csv(out / 'candidates.csv')
    groups = pd.read_csv(out / 'group_summary.csv')
    if len(events) != settings['n_candidates'] or len(events) != groups.n_candidates.sum():
        raise ValueError('Candidate totals disagree.')
    if (not events.recording.eq(recording).all() or events.candidate_id.duplicated().any()
            or (events.onset_sample >= events.stop_sample).any()
            or (events.n_peaks_first_window < 4).any()):
        raise ValueError('Candidate identity, intervals or peak counts are invalid.')
    for g in groups.itertuples():
        subset = events.loc[(events.brain_area == g.brain_area) & (events.channel == g.channel)]
        if (len(subset) != g.n_candidates or (subset.onset_s < 0).any()
                or (subset.stop_s > g.duration_s).any()):
            raise ValueError('Group counts or recording bounds disagree.')
    return settings, events, groups


def validate_exports(recording, max_per_group=100):
    settings, events, groups = validate_detection(recording)
    out = output_directory(recording)
    index = pd.read_csv(out / 'examples_index.csv')
    selected = select_plot_candidates(events, max_per_group)
    if (len(index) != len(selected) or index.candidate_id.duplicated().any()
            or not index.recording.eq(recording).all()
            or set(index.candidate_id) != set(selected.candidate_id)
            or not all((out / name).is_file() for name in index.image)):
        raise ValueError('Example images do not cover selected candidates.')
    manifest = json.loads((out / 'timelines_5min' / 'timeline_manifest.json').read_text())
    if (sum(w['n_candidate_onsets'] for w in manifest) != len(events)
            or manifest[0]['window_start_s'] != 0
            or manifest[-1]['window_stop_s'] != groups.duration_s.max()):
        raise ValueError('Timelines do not cover all detections and recording time.')
    for w in manifest:
        if w['recording'] != recording:
            raise ValueError('Timeline animal identity mismatch.')
        window = events.loc[(events.onset_s >= w['window_start_s']) &
                            (events.onset_s < w['window_stop_s'])]
        if len(window) != w['n_candidate_onsets']:
            raise ValueError('Timeline window count disagrees with the candidate table.')
        for g in groups.itertuples():
            expected = int(((window.brain_area == g.brain_area) & (window.channel == g.channel)).sum())
            if expected != w['group_onset_counts'][f'area_{g.brain_area}_group_{g.channel + 1}']:
                raise ValueError('Timeline group count disagrees with the candidate table.')
        for ext in ('.png', '.svg', '.pdf'):
            if not (out / 'timelines_5min' / (w['stem'] + ext)).is_file():
                raise FileNotFoundError(w['stem'] + ext)
    for previous, following in zip(manifest, manifest[1:]):
        if previous['window_stop_s'] != following['window_start_s']:
            raise ValueError('Timeline windows overlap or have a gap.')
    preserve_legacy(out)
    trials = load_trial_table(settings['dataset'], float(groups.duration_s.max()))
    return dict(recording=recording, duration_s=float(groups.duration_s.max()),
                n_groups=len(groups), n_candidates=len(events), n_example_images=len(index),
                n_timeline_windows=len(manifest), n_excluded_trial_rows=trials.attrs['n_excluded'],
                output_directory=str(out), status='complete')


def run_animal(recording, stage, plot_workers, max_per_group):
    out = output_directory(recording)
    print(f'Animal {recording}: starting {stage}.', flush=True)
    if stage == 'detect':
        if (out / 'detection_settings.json').exists():
            settings, _, groups = validate_detection(recording)
            load_trial_table(settings['dataset'], float(groups.duration_s.max()), audit_dir=out)
            print(f'Animal {recording}: reusing complete matching detection tables.', flush=True)
        else:
            detect_all(recording=recording)
            validate_detection(recording)
        if not (out / 'full_recording_quadratic_criterium.png').exists():
            plot_overview(recording=recording)
    elif stage == 'timelines':
        marker = out / 'timelines_5min' / 'timeline_manifest.json'
        if not marker.exists():
            plot_timelines(recording=recording)
    elif stage == 'examples':
        with example_export_lock(out):
            try:
                return validate_exports(recording, max_per_group)
            except (FileNotFoundError, ValueError, KeyError):
                export_plots(workers=plot_workers, max_per_group=max_per_group, recording=recording)
            return validate_exports(recording, max_per_group)
    return dict(recording=recording, stage=stage, status='complete')


def main(recordings=None, animal_workers=2, plot_workers=4, max_per_group=100):
    source = json.loads((RESULTS / 'config.json').read_text())
    if recordings is None:
        recordings = sorted(int(p.name) for p in Path(source['dataset']).iterdir()
                            if p.is_dir() and p.name.isdigit())
    for recording in recordings:
        recording_directory(source['dataset'], recording)
    summary_dir = RESULTS / 'all_animals_quadratic_diff_criterium'
    summary_dir.mkdir(exist_ok=True)
    statuses = []
    for stage in ('detect', 'timelines', 'examples'):
        with ProcessPoolExecutor(max_workers=animal_workers) as pool:
            futures = {pool.submit(run_animal, r, stage, plot_workers, max_per_group): r
                       for r in recordings}
            for future in as_completed(futures):
                recording = futures[future]
                try:
                    result = future.result()
                except Exception:
                    error = traceback.format_exc()
                    (summary_dir / f'animal_{recording}_{stage}_error.txt').write_text(error)
                    raise
                print(f'Animal {recording}: {stage} complete.', flush=True)
                if stage == 'examples':
                    statuses.append(result)
                    pd.DataFrame(statuses).sort_values('recording').to_csv(summary_dir / 'animal_summary.csv', index=False)
    combined_groups, combined_regions = [], []
    for recording in recordings:
        out = output_directory(recording)
        groups = pd.read_csv(out / 'group_summary.csv')
        groups['candidate_rate_hz'] = groups.n_candidates / groups.duration_s
        combined_groups.append(groups)
        regions = pd.read_csv(out / 'region_summary.csv')
        regions.insert(0, 'recording', recording)
        duration = float(groups.duration_s.max())
        regions['duration_s'] = duration
        regions['candidate_rate_per_group_hz'] = regions.n_candidates / (duration * regions.n_channel_groups)
        combined_regions.append(regions)
    pd.concat(combined_groups).to_csv(summary_dir / 'group_summary.csv', index=False)
    pd.concat(combined_regions).to_csv(summary_dir / 'region_summary.csv', index=False)
    plot_cohort_summary(summary_dir)
    manifest = dict(recordings=recordings, max_examples_per_group=max_per_group,
                    detector='same signed filtered-Q criterion as animal 15',
                    counting_unit='per channel group; no cross-channel deduplication',
                    interpretation='custom-rule candidates; no artifact rejection or physiological SWR confirmation',
                    n_candidates=sum(s['n_candidates'] for s in statuses),
                    n_example_images=sum(s['n_example_images'] for s in statuses),
                    n_timeline_windows=sum(s['n_timeline_windows'] for s in statuses),
                    status='complete')
    (summary_dir / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=int, nargs='+')
    parser.add_argument('--animal-workers', type=int, default=2)
    parser.add_argument('--plot-workers', type=int, default=4)
    parser.add_argument('--max-per-group', type=int, default=100)
    parser.add_argument('--stage', choices=['detect', 'timelines', 'examples'],
                        help='Run only one export stage for explicitly selected animals.')
    args = parser.parse_args()
    if args.stage:
        if not args.recordings:
            parser.error('--stage requires --recordings')
        with ProcessPoolExecutor(max_workers=args.animal_workers) as pool:
            futures = [pool.submit(run_animal, r, args.stage, args.plot_workers, args.max_per_group)
                       for r in args.recordings]
            for future in as_completed(futures):
                print(future.result(), flush=True)
    else:
        main(args.recordings, args.animal_workers, args.plot_workers, args.max_per_group)
