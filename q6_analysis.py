"""Q6: all-recording conditional Granger connectivity, diagnostics and mouse inference."""
from pathlib import Path
from dataclasses import dataclass, asdict
from itertools import combinations
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import statsmodels
from threadpoolctl import threadpool_limits
from directional_connectivity import calculate_directional_connectivity, summarize_directional_edges

ROOT = Path(__file__).resolve().parent
DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = ROOT / 'q6_results'
DIRECTIONS = ('1->2', '1->3', '2->1', '2->3', '3->1', '3->2')
Q6_OPTIONS = ('1->2', '3->2', '3->1')
SCOPES = ('LFP->LFP', 'spikes->spikes', 'spikes->LFP', 'LFP->spikes')


@dataclass(frozen=True)
class Settings:
    fs: float = 500.
    bin_seconds: float = .010
    lag_bins: int = 10
    epoch_seconds: float = 60.
    max_epochs: object = None
    workers: int = 3
    alpha: float = .05
    min_qualified_epochs: int = 10
    min_qualified_fraction: float = .50
    min_mice: int = 8
    bootstrap_repeats: int = 10000
    seed: int = 6


def validate_settings(s):
    if (not np.isfinite([s.fs, s.bin_seconds, s.epoch_seconds, s.alpha,
                         s.min_qualified_fraction]).all()
            or min(s.fs, s.bin_seconds, s.epoch_seconds) <= 0
            or not 0 < s.alpha < 1 or not 0 < s.min_qualified_fraction <= 1):
        raise ValueError('Invalid settings.')
    for value in (s.lag_bins, s.workers, s.min_qualified_epochs, s.min_mice, s.bootstrap_repeats):
        if not isinstance(value, int) or value < 1:
            raise ValueError('Counts must be positive integers.')
    if not 2 <= s.min_mice <= 22:
        raise ValueError('Exact inference supports 2–22 mice.')


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def discover(data):
    folders = sorted({p.parent for pattern in ('*/lfp_1.npy', '*/*/lfp_1.npy')
                      for p in Path(data).glob(pattern) if p.parent.name.isdigit()},
                     key=lambda p: int(p.name))
    if not folders or len({int(p.name) for p in folders}) != len(folders):
        raise ValueError('Need unique numeric recording folders with LFP files.')
    return folders


def inspect_inputs(folders):
    records, manifest = [], []
    for folder in folders:
        rec = int(folder.name)
        hashes, lengths, channels = [], [], []
        for name in ('lfp_1.npy','lfp_2.npy','lfp_3.npy','spikes.npy','clusters.npy','brain_area.npy'):
            path = folder / name
            if not path.exists():
                manifest.append(dict(num_rec=rec, name=name, path=str(path.resolve()),
                                     bytes=0, mtime_ns=0, sha256='missing'))
                if name.startswith('lfp_'):
                    raise FileNotFoundError(path)
                continue
            stat = path.stat()
            digest = sha256_file(path)
            manifest.append(dict(num_rec=rec, name=name, path=str(path.resolve()),
                                 bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest))
            if name.startswith('lfp_'):
                raw = np.load(path, mmap_mode='r', allow_pickle=False)
                if raw.ndim not in (1,2):
                    raise ValueError(f'Invalid LFP shape: {path}')
                hashes.append(digest)
                lengths.append(raw.shape[-1])
                channels.append(1 if raw.ndim == 1 else raw.shape[0])
        records.append(dict(num_rec=rec, folder=str(folder.resolve()), n_lfp_samples=min(lengths),
                            equal_lfp_lengths=len(set(lengths)) == 1,
                            channels_1=channels[0], channels_2=channels[1], channels_3=channels[2],
                            lfp_identity=':'.join(hashes)))
        print(f'Hashed recording {rec}', flush=True)
    records = pd.DataFrame(records)
    groups = [list(v) for v in records.groupby('lfp_identity').num_rec.agg(list) if len(v) > 1]
    records['duplicate_group'] = records.num_rec.map(
        {rec: ','.join(map(str,g)) for g in groups for rec in g}).fillna('')
    duplicate_members = {rec for g in groups for rec in g}
    representatives = {min(g) for g in groups}
    records['lfp_primary'] = ~records.num_rec.isin(duplicate_members)
    records['lfp_representative'] = ~records.num_rec.isin(duplicate_members - representatives)
    return pd.DataFrame(manifest), records


def add_cohort_flags(edges, records):
    edges = edges.copy()
    edges['num_rec'] = edges.num_rec.astype(int)
    info = records.set_index('num_rec')
    lfp_model = edges.modality.ne('spike-spike')
    edges['cohort_eligible'] = ~lfp_model | edges.num_rec.map(info.lfp_primary)
    edges['representative_eligible'] = ~lfp_model | edges.num_rec.map(info.lfp_representative)
    edges['scope'] = (np.where(edges.source_signal.str.startswith('spikes'), 'spikes', 'LFP')
                      + '->' + np.where(edges.target_signal.str.startswith('spikes'), 'spikes', 'LFP'))
    edges['direction'] = edges.source_region.astype(str) + '->' + edges.target_region.astype(str)
    return edges


def signflip(d):
    d = np.asarray(d, float)
    if not 1 <= len(d) <= 22:
        raise ValueError('Exact sign flips require 1–22 mice.')
    count = 0
    for start in range(0, 2**len(d), 4096):
        bits = np.arange(start, min(start+4096, 2**len(d)), dtype=np.uint64)
        signs = 2*((bits[:,None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)-1
        count += np.count_nonzero(np.abs((signs*d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
    return count / 2**len(d)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def group_analysis(edges, qc, records, s):
    """Epoch medians first; mice paired across every direction within a family."""
    keys = ['num_rec','scope','direction']
    checks = qc.copy()
    for label in ('stable','adf_pass'):
        if label not in checks:
            checks[label] = np.nan
    eligible_epoch = checks.loc[checks.epoch.notna() & checks.modality.notna()]
    # Denominator includes attempted epochs whose fitting/diagnostics failed.
    attempted = eligible_epoch.groupby(['num_rec','modality']).size()
    means = []
    for cohort, flag in (('primary','cohort_eligible'), ('representative','representative_eligible')):
        e = edges.loc[edges[flag]]
        for variant, qualified in (('all_fits_descriptive', False), ('qualified_only', True)):
            chosen = e.loc[e.inference_qualified] if qualified else e
            if chosen.empty:
                continue
            frame = chosen.groupby(keys, as_index=False).agg(
                value=('GC','median'), n_epochs=('epoch','nunique'), modality=('modality','first'))
            frame['attempted_epochs'] = [int(attempted.get((r.num_rec,r.modality),0)) for r in frame.itertuples()]
            frame['retained_fraction'] = frame.n_epochs / frame.attempted_epochs
            if qualified:
                frame = frame.loc[(frame.n_epochs >= s.min_qualified_epochs) &
                                  (frame.retained_fraction >= s.min_qualified_fraction)]
            frame['cohort'], frame['variant'] = cohort, variant
            means.append(frame)
    columns = keys + ['value','n_epochs','modality','attempted_epochs','retained_fraction','cohort','variant']
    per_mouse = pd.concat(means, ignore_index=True) if means else pd.DataFrame(columns=columns)
    summary, contrasts = [], []
    for key, frame in per_mouse.groupby(['cohort','variant','scope']):
        cohort, variant, scope = key
        families = [('all_six', DIRECTIONS)]
        if scope == 'LFP->LFP':
            families.append(('questionnaire_options', Q6_OPTIONS))
        for family, directions in families:
            wide = frame.pivot(index='num_rec', columns='direction', values='value').reindex(columns=directions).dropna()
            if wide.empty:
                continue
            n = len(wide)
            v = wide.to_numpy()
            seed = list(hashlib.sha256(str((key,family)).encode()).digest()[:8])
            rng = np.random.default_rng(np.random.SeedSequence([s.seed,*seed]))
            boot = v[rng.integers(n,size=(s.bootstrap_repeats,n))].mean(axis=1)
            base = dict(cohort=cohort, variant=variant, scope=scope, family=family,
                        n_mice=n, mouse_ids=','.join(map(str,wide.index)))
            for j, direction in enumerate(directions):
                summary.append(dict(**base, direction=direction, mean=v[:,j].mean(),
                    ci_low=np.quantile(boot[:,j],.025) if n >= s.min_mice else np.nan,
                    ci_high=np.quantile(boot[:,j],.975) if n >= s.min_mice else np.nan))
            for i,j in combinations(range(len(directions)),2):
                d = v[:,i] - v[:,j]
                delta = boot[:,i] - boot[:,j]
                contrasts.append(dict(**base, direction_a=directions[i], direction_b=directions[j],
                    difference=d.mean(), ci_low=np.quantile(delta,.025) if n >= s.min_mice else np.nan,
                    ci_high=np.quantile(delta,.975) if n >= s.min_mice else np.nan,
                    p=signflip(d) if variant == 'qualified_only' and n >= s.min_mice else np.nan))
    scols = ['cohort','variant','scope','family','n_mice','mouse_ids','direction','mean','ci_low','ci_high']
    ccols = ['cohort','variant','scope','family','n_mice','mouse_ids','direction_a','direction_b','difference','ci_low','ci_high','p']
    summary, contrasts = pd.DataFrame(summary,columns=scols), pd.DataFrame(contrasts,columns=ccols)
    contrasts['p_holm'] = np.nan
    for _, group in contrasts.groupby(['cohort','variant','scope','family']):
        idx = group.index[group.p.notna()]
        contrasts.loc[idx,'p_holm'] = holm(contrasts.loc[idx,'p'])
    return dict(per_mouse=per_mouse, direction_summary=summary, paired_comparisons=contrasts)


def run_all(data=DATA, out=OUT, settings=Settings(), recompute=False):
    validate_settings(settings)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folders = discover(data)
    manifest, records = inspect_inputs(folders)
    versions = {m.__name__: m.__version__ for m in (np,pd,scipy,statsmodels)}
    sources = {name:sha256_file(ROOT/name) for name in ('directional_connectivity.py','q6_analysis.py')}
    base = dict(settings=asdict(settings), versions=versions, sources=sources)
    manifest.to_csv(out/'input_manifest.csv',index=False)
    records.to_csv(out/'recording_qc.csv',index=False)
    (out/'provenance.json').write_text(json.dumps(dict(**base,python=platform.python_version(),
        inputs=manifest.to_dict('records'), spike_alignment='Assumed shared zero and 500-Hz LFP clock; bounds checked'),indent=2),encoding='utf-8')
    all_edges, all_qc = [], []
    started = time.time()
    with threadpool_limits(limits=1):
        for folder in folders:
            rec = int(folder.name)
            inputs = manifest.loc[manifest.num_rec == rec].to_dict('records')
            signature = hashlib.sha256(json.dumps(dict(**base,inputs=inputs),sort_keys=True).encode()).hexdigest()
            cache = out/'checkpoints'/str(rec)
            cache.mkdir(parents=True,exist_ok=True)
            stamp = cache/'complete.json'
            reuse = not recompute and stamp.exists() and all((cache/f'{k}.csv').exists() for k in ('edges','qc'))
            if reuse:
                reuse = json.loads(stamp.read_text()).get('signature') == signature
            if reuse:
                try:
                    edges = pd.read_csv(cache/'edges.csv')
                except pd.errors.EmptyDataError:
                    edges = pd.DataFrame()
                qc = pd.read_csv(cache/'qc.csv')
                print(f'Recording {rec}: reused completed checkpoint',flush=True)
            else:
                stamp.unlink(missing_ok=True)
                result = calculate_directional_connectivity(data, recordings=[rec],
                    fs=settings.fs, bin_seconds=settings.bin_seconds, lag_bins=settings.lag_bins,
                    epoch_seconds=settings.epoch_seconds, max_epochs=settings.max_epochs,
                    alpha=settings.alpha, workers=settings.workers)
                edges, qc = result['edges'], result['qc']
                for key, frame in (('edges',edges),('qc',qc)):
                    temp = cache/f'{key}.tmp.csv'
                    frame.to_csv(temp,index=False)
                    temp.replace(cache/f'{key}.csv')
                stamp.write_text(json.dumps(dict(signature=signature)),encoding='utf-8')
            all_edges.append(edges)
            all_qc.append(qc)
            print(f'Recording {rec}: {len(edges)} fitted edges; elapsed {(time.time()-started)/60:.1f} min',flush=True)
    edges = pd.concat(all_edges,ignore_index=True)
    if edges.empty:
        raise ValueError('No fitted epochs. Inspect checkpoint qc.csv files.')
    qc = pd.concat(all_qc,ignore_index=True)
    qc['num_rec'] = qc.num_rec.astype(int)
    edges = add_cohort_flags(edges, records)
    edges, per_recording = summarize_directional_edges(edges,settings.alpha)
    result = dict(edges=edges, per_recording=per_recording, qc=qc, recording_qc=records)
    result.update(group_analysis(edges,qc,records,settings))
    for key, frame in result.items():
        frame.to_csv(out/f'{key}.csv',index=False)
    return result


def write_report(result,out=OUT,s=Settings()):
    summary, paired = result['direction_summary'], result['paired_comparisons']
    options = summary.query("cohort == 'primary' and variant == 'qualified_only' and scope == 'LFP->LFP' and family == 'questionnaire_options'")
    descriptive = summary.query("cohort == 'primary' and variant == 'all_fits_descriptive' and scope == 'LFP->LFP' and family == 'questionnaire_options'")
    lines = ['# Q6: directed functional connectivity across all animals','']
    supported = False
    if not options.empty and options.n_mice.min() >= s.min_mice:
        winner = options.loc[options['mean'].idxmax(),'direction']
        tests = paired.query("cohort == 'primary' and variant == 'qualified_only' and scope == 'LFP->LFP' and family == 'questionnaire_options'")
        relevant = tests.loc[(tests.direction_a == winner) | (tests.direction_b == winner)]
        difference = np.where(relevant.direction_a == winner,relevant.difference,-relevant.difference)
        supported = len(relevant) == 2 and (difference > 0).all() and (relevant.p_holm < s.alpha).all()
        lines.append(f'**Among the questionnaire options, {winner} has the highest qualified-fit mean.** '+
            ('It exceeds both alternatives in corrected paired tests.' if supported else
             'A unique strongest option is not established by corrected paired tests.'))
    else:
        lines.append('**Not enough diagnostically qualified, independent mice to establish the strongest directed connection.**')
    if not descriptive.empty:
        top = descriptive.loc[descriptive['mean'].idxmax()]
        lines.extend(['',f'Descriptively, {top.direction} has the highest mean among the three questionnaire options '
                      f'({top["mean"]:.5f}; {int(top.n_mice)} mice). This includes diagnostic-warning fits and is not a validated directional inference.'])
    lines.extend(['','## Fitted-score rankings (descriptive)','',
                  '| Signals | Largest mean direction | Mean GC | Mice |','|---|---|---:|---:|'])
    for scope,g in summary.query("cohort == 'primary' and variant == 'all_fits_descriptive' and family == 'all_six'").groupby('scope'):
        row = g.loc[g['mean'].idxmax()]
        lines.append(f'| {scope} | {row.direction} | {row["mean"]:.5f} | {int(row.n_mice)} |')
    lines.extend(['','## Questionnaire LFP options','',
                  '| Variant | Direction | Mean GC | Pointwise 95% mouse CI | Mice |',
                  '|---|---|---:|---|---:|'])
    for frame in (descriptive,options):
        for row in frame.itertuples():
            lines.append(f'| {row.variant} | {row.direction} | {row.mean:.5f} | {row.ci_low:.5f} to {row.ci_high:.5f} | {row.n_mice} |')
    counts = result['qc'].groupby(['modality','status']).size().rename('n').reset_index()
    lines.extend(['','## Model diagnostics','', '| Model | Status | Epochs / exclusion records |','|---|---|---:|'])
    for row in counts.itertuples():
        lines.append(f'| {row.modality} | {row.status} | {row.n} |')
    lines.extend(['','## Design and inference','',
        f'Attempted {len(result["recording_qc"])} recordings. Sampling {s.fs:g} Hz; {1000*s.bin_seconds:g}-ms bins; '
        f'{s.lag_bins} lags ({1000*s.bin_seconds*s.lag_bins:g}-ms maximum history); '
        f'complete {s.epoch_seconds:g}-s nonoverlapping epochs. max_epochs={s.max_epochs}.', '',
        'LFP channels are reduced by their exact median, then boxcar averaged within bins. Spikes are pooled within each area '
        'and counted in the same bins. All three areas enter each model. Mixed six-signal models condition on the other four signals. '
        'No zero-phase temporal filtering or automatic spike realignment is applied. Complete epochs use the entire recording; trailing incomplete epochs are discarded.', '',
        'The original 10-ms/100-ms/60-s model is retained. GC is log(restricted/full residual variance), in natural-log units. '
        'The optimized single-target Wald calculation is algebraically equivalent to the original restricted regressions and statsmodels VAR F tests; independent tests check equality.', '',
        'Qualified models require stability, ADF p<0.05 for every input, and residual-whiteness p>=0.05. '
        f'A qualified mouse summary additionally requires at least {s.min_qualified_epochs} qualified epochs and '
        f'{100*s.min_qualified_fraction:g}% of all attempted epochs for that model. These thresholds precede ranking. '
        'A diagnostic pass does not prove model adequacy. Failure of these checks makes fitted-score rankings descriptive.', '',
        'Each mouse contributes its median across retained epochs. Group means give mice equal weight. '
        f'Pointwise 95% intervals use {s.bootstrap_repeats} paired mouse resamples. Complete mice are paired across all directions '
        f'in each family. Group p values are reported only for qualified summaries with at least {s.min_mice} mice; '
        'exact two-sided sign flips assume independent mice and symmetric paired differences. Epochs are not biological replicates. '
        'Holm correction covers 3 contrasts among the questionnaire LFP options; exploratory all-six families have 15 contrasts per signal scope/cohort. '
        'These families are separate; there is no global correction across all exploratory analyses.', '',
        'Epoch-level BH correction is applied once across all qualified, primary-cohort exported tests in the completed dataset run. '
        'Those tests ask whether individual predictive coefficients are zero; they are not the mouse-level tests of which direction is largest.', '',
        '## Coverage and duplicates','',
        'LFP-only fits remain available when spike/LFP timing or metadata fails. The inherited whole-recording alignment check '
        'excludes spike and mixed models when any spike is outside [0, LFP_samples/fs); no offsets are invented. '
        'Bounds agreement alone cannot establish exact synchronization.', '',
        'Primary LFP-dependent comparisons exclude every member of exact duplicated-LFP groups. '
        'A sensitivity keeps the lowest-ID representative. Spike-only models do not use LFP values and are not excluded merely because LFP files duplicate. '
        'Exact duplicate groups: '+str(result['recording_qc'].loc[result['recording_qc'].duplicate_group.ne(''),['num_rec','duplicate_group']].to_dict('records'))+'.', '',
        'Inspect recording_qc.csv, qc.csv, per_mouse.csv, direction_summary.csv and paired_comparisons.csv for actual cohorts, '
        'retained epoch fractions and missing estimates. Input SHA-256 hashes and source/version provenance are exported; '
        'completed per-mouse checkpoints can be resumed only with matching inputs, settings and source.', '',
        '## Interpretation limits','',
        'Conditional Granger connectivity measures predictive directionality, not anatomical or intervention-based causation. '
        'Shared inputs, reference, signal mixing, behavior, unobserved areas and unequal recorded neuron counts can affect estimates. '
        'Boxcar averaging has limited anti-alias rejection. This is a time-domain model, not frequency-specific connectivity. '
        'Sparse spike counts are treated by a linear population model rather than a point-process model. '
        'Mouse bootstrap intervals do not propagate every source of within-mouse estimation uncertainty. '
        'The largest all-six direction may be absent from the questionnaire choices; both rankings are explicitly retained.', '',
        'Sources: [statsmodels VAR Granger F test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_causality.html); '
        '[VAR residual-whiteness test](https://www.statsmodels.org/stable/generated/statsmodels.tsa.vector_ar.var_model.VARResults.test_whiteness.html).'])
    report = '\n'.join(lines)
    Path(out,'report.md').write_text(report,encoding='utf-8')
    return report


def plot_results(result,out=OUT):
    import matplotlib.pyplot as plt
    table = result['direction_summary']
    fig, axes = plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for i,variant in enumerate(('all_fits_descriptive','qualified_only')):
        for j,scope in enumerate(SCOPES):
            ax = axes[i,j]
            g = table.query("cohort == 'primary' and family == 'all_six' and variant == @variant and scope == @scope")
            matrix = np.full((3,3),np.nan)
            for row in g.itertuples():
                a,b = map(int,row.direction.split('->'))
                matrix[a-1,b-1] = row.mean
            image = ax.imshow(np.ma.masked_invalid(matrix),vmin=0,cmap='viridis')
            for (a,b),value in np.ndenumerate(matrix):
                if np.isfinite(value):
                    ax.text(b,a,f'{value:.4f}',ha='center',va='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
            if g.empty:
                ax.text(1,1,'No eligible mice',ha='center',va='center')
            ax.set(xticks=range(3),yticks=range(3),xticklabels=[1,2,3],yticklabels=[1,2,3],
                   xlabel='Target area',ylabel='Source area',title=f'{scope}\n{variant}; n={0 if g.empty else int(g.n_mice.iloc[0])}')
            fig.colorbar(image,ax=ax,shrink=.7,label='Mean mouse median GC')
    fig.savefig(Path(out,'directed_connectivity_all_mice.png'),dpi=160)
    plt.show()
    fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,variant in zip(axes,('all_fits_descriptive','qualified_only')):
        frame = result['per_mouse'].query("cohort == 'primary' and scope == 'LFP->LFP' and variant == @variant")
        wide = frame.pivot(index='num_rec',columns='direction',values='value').reindex(columns=Q6_OPTIONS).dropna()
        if wide.empty:
            ax.text(.5,.5,'No eligible mice',transform=ax.transAxes,ha='center')
        else:
            for _,row in wide.iterrows():
                ax.plot(range(3),row,'o-',color='gray',alpha=.35,lw=.8)
            ax.plot(range(3),wide.mean(),'o-',color='black',lw=2)
        ax.set(xticks=range(3),xticklabels=Q6_OPTIONS,ylabel='Mouse median GC',title=f'{variant}; n={len(wide)}')
    fig.savefig(Path(out,'questionnaire_options.png'),dpi=160)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--recompute',action='store_true')
    args = parser.parse_args()
    computed = run_all(args.data,args.out,recompute=args.recompute)
    print(write_report(computed,args.out))
    plot_results(computed,args.out)
