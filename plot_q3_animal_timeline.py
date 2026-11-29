"""Plot whole-recording trial phases and candidate intervals by area/channel group."""
import argparse
import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def _format_minutes(value: float) -> str:
    rounded = round(value)
    if abs(value - rounded) < 1e-9:
        return f"{int(rounded)}m"
    return f"{value:.2f}m".replace('.', 'p')


def run(
    recording='15',
    out=None,
    chunk_minutes: float = 10.0,
    save_full: bool = False,
    *,
    events_csv: Optional[Path] = None,
    groups_csv: Optional[Path] = None,
):
    results = ROOT / 'q3_results'
    config = json.loads((results / 'config.json').read_text(encoding='utf-8'))
    threshold = float(config['selected_upper_sd'])
    recording = str(recording)
    out = Path(out) if out is not None else results / f'animal_{recording}_all_swr_{threshold:g}sd_quadratic_diff'
    out.mkdir(parents=True, exist_ok=True)
    folder = Path(config['dataset']) / recording
    if not (folder / 'lfp_1.npy').exists():
        folder = folder / recording
    trials = pd.read_csv(folder / 'trial_data.csv')
    marker_names = ['trial_start', 'stim_start', 'outcome', 'trial_end']
    marker_values = trials[marker_names].to_numpy(dtype=float)
    if (not np.isfinite(marker_values).all() or (np.diff(marker_values, axis=1) < 0).any()
            or (marker_values[1:, 0] < marker_values[:-1, -1]).any()):
        raise ValueError('Trial timestamps must be finite, ordered and nonoverlapping.')
    durations = {area: np.load(folder / f'lfp_{area}.npy', mmap_mode='r').shape[1] / config['fs']
                 for area in (1, 2, 3)}
    duration_s = durations[1]
    if len(set(durations.values())) != 1 or marker_values.min() < 0 or marker_values.max() > duration_s:
        raise ValueError('Expected a common recording duration containing all trial markers.')
    events_path = events_csv if events_csv is not None else results / 'all_swr_events.csv'
    groups_path = groups_csv if groups_csv is not None else results / 'channel_counts.csv'
    all_events = pd.read_csv(events_path, dtype={'recording': str})
    events = all_events.loc[all_events.recording == recording].copy()
    all_groups = pd.read_csv(groups_path, dtype={'recording': str})
    groups = all_groups.loc[all_groups.recording == recording].sort_values(['brain_area', 'channel'])
    if groups.empty or events.empty:
        raise ValueError('Missing groups or detections for the selected recording.')
    if events_csv is None:
        if 'upper_sd' not in events.columns or not (events.upper_sd == threshold).all():
            raise ValueError('Missing groups or detections, or inconsistent saved thresholds.')
    if ((events.start_s < 0).any() or (events.stop_s > duration_s).any()
            or events.event_id.duplicated().any()):
        raise ValueError('Candidates must have unique IDs and lie within the recording.')

    phase_specs = [
        ('Trial', 'trial_start', 'trial_end', '#bbc6d0'),
        ('Pre-stimulus', 'trial_start', 'stim_start', '#739ab8'),
        ('Stimulus -> outcome', 'stim_start', 'outcome', '#e7a248'),
        ('Outcome -> trial end', 'outcome', 'trial_end', '#a377b9'),
    ]
    n_rows = len(phase_specs) + 1 + len(groups)
    ys = np.arange(n_rows - 1, -1, -1)
    labels, rows = [], []
    fig, ax = plt.subplots(figsize=(22, 10))
    fig.subplots_adjust(left=.235, right=.985, bottom=.15, top=.81)
    for i, (label, start_key, stop_key, color) in enumerate(phase_specs):
        y = ys[i]
        starts = trials[start_key].to_numpy() / 60
        widths = (trials[stop_key] - trials[start_key]).to_numpy() / 60
        ax.broken_barh(list(zip(starts, widths)), (y - .30, .60), facecolors=color,
                       edgecolors='none', zorder=2)
        if start_key == 'outcome':
            ax.vlines(starts, y - .33, y + .33, color='#74398e', lw=.45, zorder=3)
        labels.append(label)
        rows.append(dict(row=label, kind='trial interval', n_intervals=len(trials),
                         start_column=start_key, stop_column=stop_key,
                         total_interval_s=float((trials[stop_key] - trials[start_key]).sum())))
    y = ys[len(phase_specs)]
    ax.vlines(trials.trial_end.to_numpy() / 60, y - .30, y + .30, color='#343434', lw=.6, zorder=3)
    labels.append('Trial end (timestamp)')
    rows.append(dict(row=labels[-1], kind='instantaneous timestamp', n_intervals=len(trials),
                     start_column='trial_end', stop_column='trial_end', total_interval_s=0.0))
    colors = {1: '#2460a7', 2: '#c36c27', 3: '#38844d'}
    group_sizes = {}
    for j, group in enumerate(groups.itertuples()):
        y = ys[len(phase_specs) + 1 + j]
        selected = events.loc[(events.brain_area == group.brain_area) & (events.channel == group.channel)]
        count = len(selected)
        if count != group.n_detections:
            raise ValueError('Saved per-group counts and event rows disagree.')
        group_sizes[f'area_{group.brain_area}_group_{group.channel + 1}'] = count
        ax.axhspan(y - .47, y + .47, color=colors[group.brain_area], alpha=.045, zorder=0)
        ax.broken_barh(list(zip(selected.start_s / 60, (selected.stop_s - selected.start_s) / 60)),
                       (y - .28, .56), facecolors=colors[group.brain_area], edgecolors='none', zorder=2)
        # Peak ticks keep brief candidates visible at a full-recording scale;
        # the bars themselves retain their measured duration.
        ax.vlines(selected.peak_s.to_numpy() / 60, y - .33, y + .33,
                   color=colors[group.brain_area], lw=.65, alpha=.9, zorder=3)
        labels.append(f'Area {group.brain_area} / group {group.channel + 1} '
                      f'(raw {group.raw_channel_start + 1}-{group.raw_channel_stop}) | n={count}')
        rows.append(dict(row=labels[-1], kind='merged candidate interval', n_intervals=count,
                         brain_area=group.brain_area, zero_based_group=group.channel,
                         raw_channel_start=group.raw_channel_start, raw_channel_stop=group.raw_channel_stop,
                         total_interval_s=float((selected.stop_s - selected.start_s).sum())))
    if sum(group_sizes.values()) != len(events):
        raise ValueError('Not every candidate is assigned to a displayed group.')
    ax.set(yticks=ys, yticklabels=labels, ylim=(-.65, n_rows - .35),
            xlim=(0, duration_s / 60), xlabel='Time from recording start (minutes)',
            ylabel='Trial phase / candidate channel group')
    ax.tick_params(axis='y', labelsize=10, length=0, pad=10)
    ax.tick_params(axis='x', labelsize=10)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(axis='x', which='major', color='0.80', linewidth=.7, zorder=0)
    ax.grid(axis='y', color='0.92', linewidth=.6, zorder=0)
    ax.axhline(ys[len(phase_specs)] - .5, color='0.5', lw=.8)
    for area in (1, 2):
        matches = [i for i, row in enumerate(rows) if row.get('brain_area') == area]
        if matches:
            ax.axhline(ys[max(matches)] - .5, color='0.75', lw=.7)
    top = ax.secondary_xaxis('top', functions=(lambda x: x * 60, lambda x: x / 60))
    top.set_xlabel('Time from recording start (seconds)', labelpad=8)
    top.xaxis.set_major_locator(MultipleLocator(600))
    duration_min = duration_s / 60

    title_text = fig.suptitle(
        f'Animal {recording}: trial and ripple-candidate timeline\n'
        f'0-{duration_s:,.3f} s ({duration_min:.2f} min) | {len(trials)} trials | '
        f'{len(events):,} merged candidates, peak > {threshold:g} x envelope SD',
        fontsize=17,
        y=.975,
    )
    handles = [Patch(facecolor=colors[a], label=f'Area {a} candidates') for a in (1, 2, 3)]
    handles.append(Line2D([], [], color='#343434', marker='|', ls='none', markersize=9,
                          label='Ticks: candidate peaks / trial-end timestamps'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.60, .065), ncol=4,
                frameon=False, fontsize=10)
    fig.text(.235, .025,
             'Phase bars span recorded timestamps; the outcome row is outcome-to-trial-end, not outcome-delivery duration.\n'
             'Candidate bars retain detected duration; peak ticks keep short events visible. Groups are numbered from 1; simultaneous detections count separately.',
             fontsize=9, va='bottom')
    metadata = dict(
        recording=recording,
        duration_s=duration_s,
        duration_min=duration_min,
        n_trials=len(trials),
        n_candidates=len(events),
        threshold_sd=threshold,
        n_groups=len(groups),
        n_rows=n_rows,
        group_counts=group_sizes,
        chunk_minutes=float(chunk_minutes) if chunk_minutes else 0.0,
        save_full=bool(save_full),
        x_axis_bottom='minutes from recording start',
        x_axis_top='seconds from recording start',
        trial_phase_rows=[spec[0] for spec in phase_specs] + ['Trial end (timestamp)'],
        source_trial_csv=str(folder / 'trial_data.csv'),
        source_candidates=str(results / 'all_swr_events.csv'),
        trial_timing='same zero-origin clock as Q3; no inferred offsets',
        point_markers='trial ends and candidate envelope peaks; no duration assigned to trial-end timestamps',
        outcome_phase='recorded outcome timestamp to trial_end; not measured outcome-delivery duration',
    )

    saved = []

    def save_view(stem: Path, window_start_min=None, window_stop_min=None):
        local_metadata = dict(metadata)
        if window_start_min is not None and window_stop_min is not None:
            local_metadata.update(
                window_start_min=float(window_start_min),
                window_stop_min=float(window_stop_min),
                window_start_s=float(window_start_min * 60),
                window_stop_s=float(window_stop_min * 60),
            )
        fig.savefig(
            stem.with_suffix('.png'),
            dpi=220,
            metadata={'TimelineSummary': json.dumps(local_metadata)},
            pil_kwargs={'compress_level': 3},
        )
        fig.savefig(stem.with_suffix('.svg'))
        fig.savefig(stem.with_suffix('.pdf'))
        saved.append(str(stem))
        print(f'Saved PNG, SVG and PDF: {stem}', flush=True)

    if chunk_minutes and chunk_minutes > 0:
        chunk_minutes = float(chunk_minutes)
        window_starts = np.arange(0, duration_min, chunk_minutes)
        for start in window_starts:
            stop = float(min(start + chunk_minutes, duration_min))
            ax.set_xlim((float(start), stop))
            title_text.set_text(
                f'Animal {recording}: trial and ripple-candidate timeline\n'
                f'{start:.2f}-{stop:.2f} min (of {duration_min:.2f} min) | {len(trials)} trials | '
                f'{len(events):,} merged candidates, peak > {threshold:g} x envelope SD'
            )
            stem = out / (
                f'animal_{recording}_timeline_{_format_minutes(float(start))}_to_{_format_minutes(stop)}'
            )
            save_view(stem, window_start_min=float(start), window_stop_min=float(stop))

    if save_full or not (chunk_minutes and chunk_minutes > 0):
        ax.set_xlim((0, duration_min))
        title_text.set_text(
            f'Animal {recording}: trial and ripple-candidate timeline\n'
            f'0-{duration_s:,.3f} s ({duration_min:.2f} min) | {len(trials)} trials | '
            f'{len(events):,} merged candidates, peak > {threshold:g} x envelope SD'
        )
        stem = out / f'animal_{recording}_full_recording_timeline'
        save_view(stem, window_start_min=0.0, window_stop_min=float(duration_min))

    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / f'animal_{recording}_timeline_rows.csv', index=False)
    pd.DataFrame(rows).to_csv(out / f'animal_{recording}_full_recording_timeline_rows.csv', index=False)
    metadata['saved_stems'] = saved
    (out / f'animal_{recording}_timeline_settings.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
    )
    (out / f'animal_{recording}_full_recording_timeline_settings.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
    )
    print(
        f'{n_rows} rows: 5 trial-phase/timestamp rows + {len(groups)} candidate groups; '
        f'all {len(events)} candidates and {len(trials)} trials included.',
        flush=True,
    )
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', default='15')
    parser.add_argument('--out', type=Path)
    parser.add_argument(
        '--chunk-minutes',
        type=float,
        default=10.0,
        help='Save timeline in windowed chunks (minutes). Set to 0 to disable chunking.',
    )
    parser.add_argument(
        '--save-full',
        action='store_true',
        help='Also save a full-recording timeline plot in addition to chunks.',
    )
    parser.add_argument(
        '--events-csv',
        type=Path,
        help='Optional events CSV with Q3-like columns; defaults to q3_results/all_swr_events.csv.',
    )
    parser.add_argument(
        '--groups-csv',
        type=Path,
        help='Optional channel-group CSV; defaults to q3_results/channel_counts.csv.',
    )
    args = parser.parse_args()
    run(
        args.recording,
        args.out,
        chunk_minutes=args.chunk_minutes,
        save_full=args.save_full,
        events_csv=args.events_csv,
        groups_csv=args.groups_csv,
    )

