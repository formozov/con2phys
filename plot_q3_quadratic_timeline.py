"""Five-minute trial/filtered-quadratic-estimator timelines for animal 15."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from q3_quadratic_criterion import filter_quadratic_curve
from save_q3_swr_examples import quadratic_channel_difference
from save_q3_quadratic_criterium import OUT, preserve_legacy


def minute_label(value):
    return f'{int(round(value))}m' if abs(value-round(value))<1e-9 else f'{value:.2f}m'.replace('.', 'p')


def peak_preserving_ranges(signal, fs, bin_samples=10):
    """Retain every bin's actual min/max, including the final partial bin."""
    starts = np.arange(0, len(signal), bin_samples)
    return dict(edges_s=np.r_[starts / fs, len(signal) / fs],
                minimum=np.minimum.reduceat(signal, starts),
                maximum=np.maximum.reduceat(signal, starts))


def run(chunk_minutes=5.0):
    if not np.isfinite(chunk_minutes) or chunk_minutes <= 0:
        raise ValueError('Use a positive finite chunk length.')
    preserve_legacy()
    settings = json.loads((OUT / 'detection_settings.json').read_text(encoding='utf-8'))
    if settings['quadratic_filter']['band_hz'] != [100.0,225.0]:
        raise ValueError('Expected the current 100-225 Hz filtered-Q analysis.')
    fs, threshold = settings['fs'], settings['threshold']
    candidates = pd.read_csv(OUT / 'candidates.csv')
    groups = pd.read_csv(OUT / 'group_summary.csv').sort_values(['brain_area','channel'])
    folder = Path(settings['dataset'])
    trials = pd.read_csv(folder / 'trial_data.csv')
    trials['trial_number'] = np.arange(1,len(trials)+1)
    marker_values = trials[['trial_start','stim_start','outcome','trial_end']].to_numpy(dtype=float)
    duration_s = float(groups.duration_s.max())
    if (not np.isfinite(marker_values).all() or (np.diff(marker_values,axis=1)<0).any()
            or (marker_values[1:,0]<marker_values[:-1,-1]).any()
            or marker_values.min()<0 or marker_values.max()>duration_s):
        raise ValueError('Invalid trial timing or clock bounds.')
    if (candidates.onset_s<0).any() or (candidates.stop_s>duration_s).any() or candidates.candidate_id.duplicated().any():
        raise ValueError('Invalid candidate bounds or IDs.')
    curves, group_events = {}, {}
    bin_samples = 10
    for group in groups.itertuples():
        key = (group.brain_area,group.channel)
        raw = np.load(folder / f'lfp_{group.brain_area}.npy',mmap_mode='r')
        if raw.shape[1]/fs != duration_s:
            raise ValueError('Brain regions must share the same recording duration.')
        raw_q = quadratic_channel_difference(raw[group.raw_channel_start:group.raw_channel_stop])
        q = filter_quadratic_curve(raw_q,fs,tuple(settings['quadratic_filter']['band_hz']),
                                   settings['quadratic_filter']['order'])
        curves[key] = peak_preserving_ranges(q,fs,bin_samples)
        selected = candidates.loc[(candidates.brain_area==group.brain_area)&(candidates.channel==group.channel)]
        if len(selected)!=group.n_candidates:
            raise ValueError('Candidate table and group counts disagree.')
        group_events[key] = selected
        print(f'Prepared filtered Q: area {group.brain_area}, group {group.channel+1}.',flush=True)
    output = OUT / 'timelines_5min' if chunk_minutes==5 else OUT / f'timelines_{chunk_minutes:g}min'
    output.mkdir(parents=True,exist_ok=True)
    phase_specs = [('Trial','trial_start','trial_end','#bbc6d0'),
                   ('Pre-stimulus','trial_start','stim_start','#739ab8'),
                   ('Stimulus -> outcome','stim_start','outcome','#e7a248'),
                   ('Outcome -> trial end','outcome','trial_end','#a377b9')]
    colors = {1:'#2460a7',2:'#c36c27',3:'#38844d'}
    n_rows = 5+len(groups)
    ys = np.arange(n_rows-1,-1,-1)
    q_lower,q_upper = settings['plotting']['quadratic_y_limits']
    manifest, window_counts = [], []
    all_assigned = []
    for window_start in np.arange(0,duration_s,chunk_minutes*60):
        window_stop = min(window_start+chunk_minutes*60,duration_s)
        visible_trials = trials.loc[(trials.trial_start<window_stop)&(trials.trial_end>window_start)]
        visible_onsets = candidates.loc[(candidates.onset_s>=window_start)&(candidates.onset_s<window_stop)]
        all_assigned.extend(visible_onsets.candidate_id.tolist())
        fig,ax = plt.subplots(figsize=(22,10))
        fig.subplots_adjust(left=.245,right=.985,bottom=.16,top=.83)
        labels = []
        for i,(label,start_key,stop_key,color) in enumerate(phase_specs):
            left = np.maximum(visible_trials[start_key].to_numpy(),window_start)
            right = np.minimum(visible_trials[stop_key].to_numpy(),window_stop)
            valid = right>left
            ax.broken_barh(list(zip(left[valid]/60,(right[valid]-left[valid])/60)),
                           (ys[i]-.30,.60),facecolors=color,edgecolors='none',zorder=2)
            labels.append(label)
        ends = trials.loc[(trials.trial_end>=window_start)&(trials.trial_end<window_stop),'trial_end']
        ax.vlines(ends/60,ys[4]-.30,ys[4]+.30,color='0.25',lw=.6,zorder=3)
        labels.append('Trial end (timestamp)')
        counts = {}
        for j,group in enumerate(groups.itertuples()):
            key = (group.brain_area,group.channel)
            y = ys[5+j]
            baseline,height = y-.29,.60
            color = colors[group.brain_area]
            curve = curves[key]
            mask = (curve['edges_s'][:-1]<window_stop)&(curve['edges_s'][1:]>window_start)
            ii = np.flatnonzero(mask)
            first,last = int(ii[0]),int(ii[-1])
            edges = curve['edges_s'][first:last+2].copy()
            edges[0],edges[-1] = max(edges[0],window_start),min(edges[-1],window_stop)
            low = np.clip(curve['minimum'][first:last+1],q_lower,q_upper)
            high = np.clip(curve['maximum'][first:last+1],q_lower,q_upper)
            # Row coordinates show the same fixed Q scale for all groups.
            low_y = baseline+height*(np.r_[low,low[-1]]-q_lower)/(q_upper-q_lower)
            high_y = baseline+height*(np.r_[high,high[-1]]-q_lower)/(q_upper-q_lower)
            ax.axhspan(y-.48,y+.48,color=color,alpha=.04,zorder=0)
            ax.fill_between(edges/60,low_y,high_y,step='post',color=color,alpha=.35,lw=0,zorder=2)
            ax.step(edges/60,high_y,where='post',color=color,lw=.45,alpha=.9,zorder=3)
            threshold_y = baseline+height*(threshold-q_lower)/(q_upper-q_lower)
            ax.hlines(threshold_y,window_start/60,window_stop/60,color='#bd2e29',ls='--',lw=.7,zorder=4)
            ax.hlines(baseline,window_start/60,window_stop/60,color='0.65',lw=.35,zorder=1)
            events = group_events[key]
            overlaps = events.loc[(events.onset_s<window_stop)&(events.stop_s>window_start)]
            left = np.maximum(overlaps.onset_s.to_numpy(),window_start)
            right = np.minimum(overlaps.stop_s.to_numpy(),window_stop)
            ax.broken_barh(list(zip(left/60,(right-left)/60)),(y-.45,.095),facecolors='0.15',
                           edgecolors='none',zorder=5)
            onsets = events.loc[(events.onset_s>=window_start)&(events.onset_s<window_stop)]
            ax.vlines(onsets.onset_s/60,y-.46,y-.33,color='0.1',lw=.45,zorder=6)
            counts[f'area_{group.brain_area}_group_{group.channel+1}'] = len(onsets)
            labels.append(f'Area {group.brain_area} / group {group.channel+1} '
                          f'(raw {group.raw_channel_start+1}-{group.raw_channel_stop}) | n={len(onsets):,}')
            window_counts.append(dict(window_start_s=window_start,window_stop_s=window_stop,
                                      brain_area=group.brain_area,channel=group.channel,
                                      n_candidate_onsets=len(onsets),n_candidate_intervals_overlapping=len(overlaps)))
        ax.set(yticks=ys,yticklabels=labels,ylim=(-.65,n_rows-.35),
               xlim=(window_start/60,window_stop/60),xlabel='Time from recording start (minutes)',
               ylabel='Trial phase / filtered quadratic difference by area and group')
        ax.tick_params(axis='y',labelsize=10,length=0,pad=10)
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.xaxis.set_minor_locator(MultipleLocator(.1))
        ax.grid(axis='x',which='major',color='0.82',lw=.65,zorder=0)
        ax.grid(axis='y',color='0.92',lw=.5,zorder=0)
        ax.axhline(ys[4]-.5,color='0.45',lw=.8)
        for area in (1,2):
            matching=[j for j,g in enumerate(groups.itertuples()) if g.brain_area==area]
            if matching: ax.axhline(ys[5+max(matching)]-.5,color='0.7',lw=.7)
        top=ax.secondary_xaxis('top',functions=(lambda x:x*60,lambda x:x/60))
        top.set_xlabel('Time from recording start (seconds)',labelpad=8)
        top.xaxis.set_major_locator(MultipleLocator(60))
        fig.suptitle(
            f'Animal 15: filtered quadratic-difference estimator and trial timeline\n'
            f'{window_start/60:.2f}-{window_stop/60:.2f} min | Q_100-225Hz >= {threshold:g}; '
            f'>= {settings["min_peaks"]} positive peaks in {settings["verification_window_ms"]:g} ms | '
            f'{len(visible_onsets):,} candidate onsets in this window',fontsize=15,y=.975)
        handles=[Patch(facecolor=colors[a],alpha=.5,label=f'Area {a}: filtered Q range') for a in (1,2,3)]
        handles += [Line2D([],[],color='#bd2e29',ls='--',label=f'Detection threshold {threshold:g}'),
                    Line2D([],[],color='0.1',lw=2,label='Candidate interval / onset')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.61,.075),ncol=5,frameon=False,fontsize=9)
        fig.text(.245,.022,
            f'Each estimator row uses the same scale [{q_lower:g}, {q_upper:g}] (input units squared); '
            'negative filtered values are outside this requested display range.\n'
            f'Overview curves preserve minima/maxima in {bin_samples/fs*1000:g}-ms bins. '
            'Detection and peak counting use the complete 500-Hz curve, not this display reduction.\n'
            'Phase bars span recorded trial markers; stimulus/outcome-delivery durations are not inferred. '
            'n counts onsets in the current half-open time window.',fontsize=8.5,va='bottom')
        stem=output/f'animal_15_timeline_{minute_label(window_start/60)}_to_{minute_label(window_stop/60)}'
        metadata=dict(recording=15,window_start_s=float(window_start),window_stop_s=float(window_stop),
                      window_start_min=float(window_start/60),window_stop_min=float(window_stop/60),
                      recording_duration_s=duration_s,n_candidate_onsets=len(visible_onsets),
                      total_candidates=len(candidates),group_onset_counts=counts,n_groups=len(groups),n_rows=n_rows,
                      quadratic_band_hz=settings['quadratic_filter']['band_hz'],threshold=threshold,
                      min_peaks=settings['min_peaks'],verification_window_ms=settings['verification_window_ms'],
                      quadratic_row_limits=[q_lower,q_upper],display_bin_samples=bin_samples,
                      display_bin_ms=bin_samples/fs*1000,display_method='peak-preserving min/max ranges; fixed positive display limits',
                      detection_uses_display_reduction=False,source_candidates=str(OUT/'candidates.csv'),
                      source_settings=str(OUT/'detection_settings.json'),source_trial_csv=str(folder/'trial_data.csv'))
        fig.savefig(stem.with_suffix('.png'),dpi=220,metadata={'QuadraticTimeline':json.dumps(metadata)},
                    pil_kwargs={'compress_level':3})
        fig.savefig(stem.with_suffix('.svg'))
        fig.savefig(stem.with_suffix('.pdf'))
        plt.close(fig)
        metadata['stem']=stem.name
        manifest.append(metadata)
        print(f'Saved {stem.name}: {len(visible_onsets):,} candidate onsets.',flush=True)
    if len(all_assigned)!=len(candidates) or set(all_assigned)!=set(candidates.candidate_id):
        raise ValueError('The time windows do not cover every candidate onset exactly once.')
    pd.DataFrame(window_counts).to_csv(output/'window_group_counts.csv',index=False)
    (output/'timeline_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    preserve_legacy()
    print(f'Completed {len(manifest)} windows covering all {len(candidates):,} detections and '
          f'{duration_s:.3f} seconds. Original SD results unchanged.',flush=True)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chunk-minutes',type=float,default=5.0)
    args=parser.parse_args()
    run(args.chunk_minutes)
