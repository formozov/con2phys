"""Run the independent quadratic-difference criterion and export onset-aligned plots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from q3_quadratic_criterion import CANDIDATE_COLUMNS, detect_quadratic_candidates, filter_quadratic_curve
from save_q3_swr_examples import quadratic_channel_difference, draw_trial_timeline, TRIAL_TIMELINE_ROWS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'q3_results'
OUT = RESULTS / 'animal_15_all_swr_10sd_quadratic_diff_criterium'
LEGACY_OUT = RESULTS / 'animal_15_all_swr_10sd_quadratic_diff'


def output_directory(recording=15):
    return RESULTS / f'animal_{int(recording)}_all_swr_10sd_quadratic_diff_criterium'


def recording_directory(dataset, recording):
    folder = Path(dataset) / str(int(recording))
    if not (folder / 'lfp_1.npy').exists():
        folder = folder / str(int(recording))
    for name in ('lfp_1.npy', 'lfp_2.npy', 'lfp_3.npy', 'trial_data.csv'):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    return folder


def load_trial_table(folder, duration_s, audit_dir=None):
    """Keep original trial numbers and omit invalid marker rows from displays only."""
    trials = pd.read_csv(Path(folder) / 'trial_data.csv')
    trials['trial_number'] = np.arange(1, len(trials) + 1)
    values = trials[['trial_start', 'stim_start', 'outcome', 'trial_end']].to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1)
    ordered = (np.diff(values, axis=1) >= 0).all(axis=1)
    bounded = ((values >= 0) & (values <= duration_s)).all(axis=1)
    valid = finite & ordered & bounded
    audit = trials.copy()
    audit['included_in_trial_display'] = valid
    audit['exclusion_reason'] = [
        '; '.join(reason for failed, reason in (
            (not f, 'nonfinite marker'), (f and not o, 'markers out of order'),
            (f and not b, 'marker outside recording')) if failed)
        for f, o, b in zip(finite, ordered, bounded)]
    if audit_dir is not None:
        audit.to_csv(Path(audit_dir) / 'trial_timing_audit.csv', index=False)
    selected = trials.loc[valid].copy()
    v = selected[['trial_start', 'stim_start', 'outcome', 'trial_end']].to_numpy(dtype=float)
    if len(v) > 1 and (v[1:, 0] < v[:-1, -1]).any():
        raise ValueError('Overlapping valid trials require inspection.')
    selected.attrs['n_excluded'] = int((~valid).sum())
    selected.attrs['n_total'] = len(trials)
    return selected


def legacy_state():
    files = [ROOT / name for name in ('q3_swr.py', 'save_q3_swr_examples.py',
             'save_q3_animal_swr.py', 'plot_q3_animal_timeline.py', 'Q3.ipynb')]
    files += [RESULTS / name for name in ('config.json', 'all_swr_candidates.csv', 'all_swr_events.csv')]
    files += [p for p in LEGACY_OUT.rglob('*') if p.is_file()]
    state = {}
    for path in files:
        stat = path.stat()
        row = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if path.suffix != '.png':
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        state[path.relative_to(ROOT).as_posix()] = row
    return state


def preserve_legacy(out=None):
    snapshot = (OUT if out is None else Path(out)) / 'legacy_snapshot.json'
    state = legacy_state()
    if snapshot.exists():
        if state != json.loads(snapshot.read_text(encoding='utf-8')):
            raise ValueError('Legacy files changed since this alternative analysis started.')
    else:
        snapshot.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')


def detect_all(threshold=1e-8, min_peaks=4, window_ms=50.0, *, recording=15, out=None):
    out = output_directory(recording) if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    preserve_legacy(out)
    source = json.loads((RESULTS / 'config.json').read_text(encoding='utf-8'))
    folder = recording_directory(source['dataset'], recording)
    fs, group_size = float(source['fs']), int(source['group_size'])
    duration_s = np.load(folder / "lfp_1.npy", mmap_mode="r").shape[1] / fs
    trials = load_trial_table(folder, duration_s, audit_dir=out)
    candidates, trigger_tables, group_rows = [], [], []
    next_id = 1
    for area in (1, 2, 3):
        input_file = folder / f'lfp_{area}.npy'
        raw = np.load(input_file, mmap_mode='r')
        if raw.ndim != 2 or raw.shape[1] / fs != duration_s:
            raise ValueError("Brain regions must share the same recording duration.")
        for channel, first in enumerate(range(0, raw.shape[0], group_size)):
            last = min(first + group_size, raw.shape[0])
            raw_q = quadratic_channel_difference(raw[first:last])
            q = filter_quadratic_curve(raw_q, fs, band=(100.0, 225.0), order=2)
            detected, triggers, peaks = detect_quadratic_candidates(
                q, fs, threshold, min_peaks, window_ms, allow_signed=True)
            metadata = dict(recording=int(recording), brain_area=area, channel=channel,
                            raw_channel_start=first, raw_channel_stop=last)
            for row in detected.to_dict('records'):
                onset = row['onset_sample']
                stop = row['stop_sample']
                row['filtered_quadratic_at_onset'] = row['quadratic_at_onset']
                row['raw_quadratic_at_onset'] = float(raw_q[onset])
                for statistic in ('sum', 'mean', 'max'):
                    key = f'quadratic_diff_event_{statistic}'
                    row[f'filtered_{key}'] = row[key]
                    row[key] = float(getattr(raw_q[onset:stop], statistic)())
                window_stop = onset + int(round(window_ms * fs / 1000))
                first_peaks = peaks[np.searchsorted(peaks, onset):np.searchsorted(peaks, window_stop)]
                row.update(**metadata, candidate_id=next_id, verification_stop_sample=window_stop,
                           verification_stop_s=window_stop / fs,
                           first_window_peak_samples=json.dumps(first_peaks.tolist()),
                           quadratic_threshold=threshold, min_required_peaks=min_peaks,
                           n_raw_channels=last - first, input_file=str(input_file))
                candidates.append(row)
                next_id += 1
            trigger_tables.append(triggers.assign(**metadata))
            group_rows.append(dict(**metadata, n_threshold_crossings=len(triggers),
                                   n_qualified_windows=int(triggers.qualified.sum()),
                                   n_candidates=len(detected), duration_s=raw.shape[1] / fs))
            print(f'Area {area}, group {channel + 1}: {len(detected)} candidates '
                  f'from {int(triggers.qualified.sum())} qualifying windows.', flush=True)
    table = pd.DataFrame(candidates)
    if table.empty:
        table = pd.DataFrame(columns=CANDIDATE_COLUMNS + [
            'candidate_id', 'recording', 'brain_area', 'channel', 'raw_channel_start',
            'raw_channel_stop', 'filtered_quadratic_at_onset', 'raw_quadratic_at_onset',
            'filtered_quadratic_diff_event_sum', 'filtered_quadratic_diff_event_mean',
            'filtered_quadratic_diff_event_max', 'verification_stop_sample',
            'verification_stop_s', 'first_window_peak_samples', 'quadratic_threshold',
            'min_required_peaks', 'n_raw_channels', 'input_file'])
    groups = pd.DataFrame(group_rows)
    table.to_csv(out / 'candidates.csv', index=False)
    groups.to_csv(out / 'group_summary.csv', index=False)
    pd.concat(trigger_tables, ignore_index=True).to_csv(out / 'threshold_crossings.csv', index=False)
    regions = groups.groupby('brain_area', as_index=False).agg(
        n_candidates=('n_candidates', 'sum'), n_channel_groups=('channel', 'size'),
        n_qualified_windows=('n_qualified_windows', 'sum'))
    regions.to_csv(out / 'region_summary.csv', index=False)
    settings = dict(
        detector='100-225 Hz filtered quadratic-difference threshold plus positive peak count', recording=int(recording),
        dataset=str(folder), fs=fs, group_size=group_size,
        quadratic_definition='Q(t) = sum_i (raw_i(t) - mean_channels(raw(t)))^2',
        input='original unfiltered channels within each consecutive channel group',
        quadratic_filter=dict(band_hz=[100.0,225.0],order=2,type='Butterworth',
                              implementation='sosfiltfilt on the full recording Q curve',
                              signed=True,rectified=False),
        threshold=threshold, threshold_comparison='filtered_Q(t) >= threshold',
        peak_definition='SciPy find_peaks positive local maxima of filtered Q(t), height >= threshold; flat peaks counted once at their center',
        min_peaks=min_peaks, verification_window_ms=window_ms,
        verification_window_samples=int(round(window_ms * fs / 1000)),
        verification_interval='[onset, onset + 50 ms); complete windows only',
        onset='first sample of an upward filtered_Q>=threshold crossing; earliest qualifying crossing after overlap grouping',
        grouping='merge overlapping qualified verification windows only; touching windows remain separate',
        candidate_interval='union of overlapping qualified verification windows; not an independently measured ripple duration',
        old_10sd_gate_used=False, old_candidate_table_used=False,
        extra_prominence_or_peak_distance=None, extra_duration_or_artifact_rule=None,
        plotting=dict(lowpass_hz=55.0, lowpass_order=4, high_band_hz=source['band'],
                      high_order=2, forward_backward=True, min_window_s=1.0,
                      time_zero='filtered quadratic candidate onset', quadratic_y_limits=[0.0, 1e-7],
                      quadratic_panel='raw Q in gray, signed band-passed Q in purple; negative part clipped by requested positive limits',
                      trial_rows=TRIAL_TIMELINE_ROWS),
        n_candidates=len(table), n_groups=len(groups),
        trial_display=dict(n_total=trials.attrs["n_total"], n_excluded=trials.attrs["n_excluded"],
                           policy="omit invalid marker rows from plots only; detect on complete LFP"),
    )
    (out / 'detection_settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')
    preserve_legacy(out)
    print(regions.to_string(index=False), flush=True)
    print(f'Total alternative candidates: {len(table)}', flush=True)
    return table, groups, settings


def select_plot_candidates(candidates, max_per_group=None):
    if max_per_group is None:
        return candidates
    if max_per_group < 1:
        raise ValueError('max_per_group must be positive.')
    selected = []
    for _, group in candidates.groupby(['brain_area', 'channel'], sort=False):
        group = group.sort_values('onset_sample')
        n = min(max_per_group, len(group))
        ranks = np.floor((np.arange(n) + .5) * len(group) / n).astype(int)
        selected.append(group.iloc[ranks])
    return pd.concat(selected, ignore_index=True) if selected else candidates


def render_group(task):
    area, channel, max_per_group, preview, out = task
    out = Path(out)
    settings = json.loads((out / 'detection_settings.json').read_text(encoding='utf-8'))
    fs = settings['fs']
    recording = settings['recording']
    candidates = pd.read_csv(out / 'candidates.csv')
    candidates = candidates.loc[(candidates.brain_area == area) & (candidates.channel == channel)]
    candidates = select_plot_candidates(candidates, max_per_group)
    input_file = Path(candidates.iloc[0].input_file)
    raw = np.load(input_file, mmap_mode='r')
    first, last = int(candidates.iloc[0].raw_channel_start), int(candidates.iloc[0].raw_channel_stop)
    average = raw[first:last].mean(axis=0)
    raw_q = quadratic_channel_difference(raw[first:last])
    q_filter = settings['quadratic_filter']
    q = filter_quadratic_curve(raw_q, fs, band=tuple(q_filter['band_hz']), order=q_filter['order'])
    plot = settings['plotting']
    low = sosfiltfilt(butter(plot['lowpass_order'], plot['lowpass_hz'], btype='lowpass', fs=fs, output='sos'), average)
    high = sosfiltfilt(butter(plot['high_order'], plot['high_band_hz'], btype='bandpass', fs=fs, output='sos'), average)
    trials = load_trial_table(input_file.parent, average.size / fs)
    plot_root = out / 'preview' if preview else out
    image_dir = plot_root / f'brain_area_{area}'
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, event in enumerate(candidates.itertuples(), 1):
        onset, stop = int(event.onset_sample), int(event.stop_sample)
        a = max(0, onset - int(.5 * fs))
        b = min(average.size, max(onset + int(.5 * fs), stop + int(.1 * fs)))
        t = (np.arange(a, b) - onset) / fs * 1000
        origin_s = onset / fs
        peak_samples = np.array(json.loads(event.first_window_peak_samples), dtype=int)
        if len(peak_samples) < settings['min_peaks'] or not (q[peak_samples] >= settings['threshold']).all():
            raise ValueError('Saved candidate peak criterion is inconsistent.')
        fig, axes = plt.subplots(5, 1, figsize=(13, 13), sharex=True)
        fig.subplots_adjust(left=.14, right=.98, bottom=.06, top=.89, hspace=.65)
        axes[0].plot(t, raw[first:last, a:b].T, color='0.65', alpha=.35, lw=.45)
        axes[0].plot(t, average[a:b], color='black', lw=1, label='Unfiltered channel-group average')
        axes[0].set_title('Raw LFP: gray = original channels; black = their arithmetic mean', fontsize=10)
        axes[0].legend(loc='upper right', fontsize=8)
        axes[1].plot(t, low[a:b], color='#2460a7', lw=1)
        axes[1].set_title('Low-frequency LFP: low-pass <55 Hz, order 4', fontsize=10)
        axes[2].plot(t, high[a:b], color='#b52a28', lw=.9)
        band = plot['high_band_hz']
        axes[2].set_title(f'High-frequency LFP: {band[0]:g}-{band[1]:g} Hz, order 2', fontsize=10)
        axes[3].plot(t, raw_q[a:b], color='0.65', lw=.7, alpha=.6, label='Raw Q')
        axes[3].plot(t, q[a:b], color='#7a4595', lw=1, label='100-225 Hz Q (signed)')
        axes[3].axhline(settings['threshold'], color='#c04a26', ls='--', lw=.9,
                        label=f'Filtered Q threshold = {settings["threshold"]:g}')
        axes[3].axvspan(0, settings['verification_window_ms'], color='#558dcc', alpha=.14,
                        label='First 50 ms verification window')
        axes[3].scatter((peak_samples - onset) / fs * 1000, q[peak_samples],
                        color='#bd2828', s=14, zorder=5, label='Qualifying Q peaks')
        axes[3].set_title(
            f'100-225 Hz filtered Q (purple, positive portion shown); raw Q (gray) | '
            f'{event.n_peaks_first_window} positive peaks in first 50 ms\n'
            f'Raw Q interval sum = {event.quadratic_diff_event_sum:.4e}; '
            f'filtered Q maximum = {event.filtered_quadratic_diff_event_max:.4e}; {last - first} channels', fontsize=10)
        axes[3].legend(loc='upper right', fontsize=6, ncol=3)
        for ax in axes:
            ax.axvspan(0, (stop - onset) / fs * 1000, color='#68b36b', alpha=.22)
            ax.axvline(0, color='0.3', ls='--', lw=.7)
            ax.set_ylabel('Amplitude\n(input units)')
            ax.grid(alpha=.15)
        axes[3].set(ylabel='Q / filtered Q\n(input units squared)', ylim=(0, 1e-7))
        visible = draw_trial_timeline(axes[4], trials, origin_s, a / fs, b / fs, onset / fs, stop / fs)
        axes[-1].set(xlabel='Time from filtered-quadratic candidate onset (ms)', xlim=(t[0], t[-1]))
        fig.suptitle(
            f'Filtered quadratic criterion: Q_100-225Hz >= {settings["threshold"]:g} and >= {settings["min_peaks"]} positive peaks in 50 ms\n'
            f'Animal {recording} | area {area} | group {channel + 1} (raw channels {first + 1}-{last}) | '
            f'onset {origin_s:.3f} s | qualified-window span {event.duration_ms:.1f} ms', fontsize=12)
        filename = f'recording_{recording}_area_{area}_group_{channel + 1:02d}_qcandidate_{event.candidate_id:06d}.png'
        metadata = dict(FigurePanelCount='5', QuadraticDifferenceYLim=json.dumps([0.0, 1e-7]),
                        DetectionCriterion='100-225 Hz filtered Q threshold plus >=4 positive peaks in 50 ms; no legacy SD gate',
                        QuadraticDetectionBandHz=json.dumps(q_filter['band_hz']),
                        FilteredCurveSigned='true', FilteredCurveRectified='false',
                        CandidateOnsetSeconds=str(origin_s), TimeZero='filtered quadratic candidate onset',
                        VerificationPeakSamples=event.first_window_peak_samples,
                        TrialTimeline=json.dumps(dict(rows=TRIAL_TIMELINE_ROWS, time_origin_s=origin_s,
                                                      trial_numbers=visible.trial_number.tolist())))
        fig.savefig(image_dir / filename, dpi=180, metadata=metadata, pil_kwargs={'compress_level': 3})
        plt.close(fig)
        row = event._asdict()
        row.pop('Index', None)
        row.update(image=(image_dir / filename).relative_to(plot_root).as_posix(),
                   plot_start_s=a / fs, plot_stop_s=b / fs, time_zero_s=origin_s)
        rows.append(row)
        if i % 100 == 0:
            print(f'Area {area}, group {channel + 1}: saved {i}/{len(candidates)} images.', flush=True)
    print(f'Finished area {area}, group {channel + 1}: {len(rows)} images.', flush=True)
    return pd.DataFrame(rows)


def export_plots(workers=8, max_per_group=None, preview=False, *, recording=15, out=None):
    out = output_directory(recording) if out is None else Path(out)
    preserve_legacy(out)
    candidates = pd.read_csv(out / 'candidates.csv')
    if candidates.empty:
        plot_root = out / 'preview' if preview else out
        plot_root.mkdir(parents=True, exist_ok=True)
        candidates.assign(image=pd.Series(dtype=str)).to_csv(plot_root / 'examples_index.csv', index=False)
        (plot_root / 'plot_selection.json').write_text(json.dumps(dict(
            total_candidates=0, plotted_candidates=0, max_per_group=max_per_group,
            selection='no qualifying candidates', time_zero='filtered quadratic candidate onset',
            n_panels=5), indent=2) + '\n', encoding='utf-8')
        print('No qualifying candidates to plot.', flush=True)
        return
    selected = select_plot_candidates(candidates, max_per_group)
    tasks = [(int(a), int(c), max_per_group, preview, str(out))
             for a, c in candidates[['brain_area', 'channel']].drop_duplicates().itertuples(index=False, name=None)]
    indexes = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(render_group, task) for task in tasks]
        for future in as_completed(futures):
            indexes.append(future.result())
            print(f'Completed {len(indexes)}/{len(tasks)} channel groups.', flush=True)
    index = pd.concat(indexes, ignore_index=True).sort_values(['brain_area', 'channel', 'onset_s'])
    if len(index) != len(selected) or set(index.candidate_id) != set(selected.candidate_id):
        raise ValueError('Image index does not cover the selected new candidates.')
    plot_root = out / 'preview' if preview else out
    index.to_csv(plot_root / 'examples_index.csv', index=False)
    (plot_root / 'plot_selection.json').write_text(json.dumps(dict(
        total_candidates=len(candidates), plotted_candidates=len(index), max_per_group=max_per_group,
        selection='all candidates' if max_per_group is None else 'evenly spaced candidate ranks by onset within each area/group',
        time_zero='filtered quadratic candidate onset', n_panels=5,
    ), indent=2) + '\n', encoding='utf-8')
    preserve_legacy(out)
    print(f'Saved {len(index)} onset-aligned five-panel images to {plot_root}', flush=True)


def plot_overview(*, recording=15, out=None):
    out = output_directory(recording) if out is None else Path(out)
    settings = json.loads((out / 'detection_settings.json').read_text(encoding='utf-8'))
    candidates = pd.read_csv(out / 'candidates.csv')
    groups = pd.read_csv(out / 'group_summary.csv')
    duration = float(groups.duration_s.max())
    trials = load_trial_table(settings["dataset"], duration)
    fig, ax = plt.subplots(figsize=(22, 10))
    fig.subplots_adjust(left=.23, right=.985, bottom=.13, top=.87)
    labels = ['Trial', 'Pre-stimulus', 'Stimulus -> outcome', 'Outcome -> trial end', 'Trial end (timestamp)']
    ys = np.arange(4 + len(groups), -1, -1)
    for j, (start_key, stop_key, color) in enumerate([
        ('trial_start','trial_end','#bbc6d0'), ('trial_start','stim_start','#739ab8'),
        ('stim_start','outcome','#e7a248'), ('outcome','trial_end','#a377b9')]):
        ax.broken_barh(list(zip(trials[start_key]/60, (trials[stop_key]-trials[start_key])/60)),
                       (ys[j]-.3,.6),facecolors=color,edgecolors='none')
    ax.vlines(trials.trial_end/60,ys[4]-.3,ys[4]+.3,color='0.25',lw=.5)
    colors={1:'#2460a7',2:'#c36c27',3:'#38844d'}
    for j,g in enumerate(groups.itertuples()):
        group=candidates.loc[(candidates.brain_area==g.brain_area)&(candidates.channel==g.channel)]
        y=ys[5+j]
        ax.axhspan(y-.45,y+.45,color=colors[g.brain_area],alpha=.04)
        ax.vlines(group.onset_s/60,y-.3,y+.3,color=colors[g.brain_area],lw=.35,alpha=.7)
        labels.append(f'Area {g.brain_area} / group {g.channel+1} | n={len(group):,}')
    ax.set(yticks=ys,yticklabels=labels,ylim=(-.6,ys[0]+.6),xlim=(0,duration/60),
           xlabel='Time from recording start (minutes)',ylabel='Trial phase / onset by area and group')
    ax.set_xticks(np.arange(0,duration/60+1,5))
    ax.grid(axis='x',alpha=.25)
    fig.suptitle(f'Animal {recording}: 100-225 Hz filtered quadratic-difference criterion | {len(candidates):,} candidates\n'
                 f'Filtered Q >= {settings["threshold"]:g} and >= {settings["min_peaks"]} positive peaks in the first 50 ms',fontsize=15)
    fig.text(.23,.035,'Ticks show candidate onsets; overlapping qualified windows are grouped. No legacy 10-SD gate is applied.\n'
             'Trial phase bars span recorded markers; no stimulus/outcome-delivery duration is inferred.',fontsize=9)
    fig.savefig(out/'full_recording_quadratic_criterium.png',dpi=180)
    fig.savefig(out/'full_recording_quadratic_criterium.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--detect-only', action='store_true')
    mode.add_argument('--plot-only', action='store_true')
    parser.add_argument('--recording', type=int, default=15)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-per-group', type=int)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    if not args.plot_only:
        detect_all(recording=args.recording)
        plot_overview(recording=args.recording)
    if not args.detect_only:
        export_plots(args.workers, args.max_per_group, args.preview, recording=args.recording)
