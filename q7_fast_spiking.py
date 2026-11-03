"""Q7: waveform-defined putative fast-spiking fractions across paired mice.
Run: python q7_fast_spiking.py. Documentation: data_structure.pdf, page 2.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = Path(__file__).resolve().parent / 'q7_results'
FS = 30_000  # Confirmed by data_structure.pdf, page 2.


def extract_units():
    rows = []
    waveforms = []
    for file in sorted(DATA.glob('*/*/waveforms.npy'), key=lambda f: int(f.parent.name)):
        folder = file.parent
        meta = np.load(folder / 'brain_area.npy', allow_pickle=True).item()
        waves = np.load(file)
        ids, areas = meta['cluster_id'], meta['brain_area']
        times = np.load(folder / 'spikes.npy')
        clusters = np.load(folder / 'clusters.npy')
        assert waves.shape == (len(ids), 128)
        assert len(ids) == len(np.unique(ids)) and len(ids) == len(areas)
        assert times.shape == clusters.shape and np.isfinite(times).all()
        assert set(np.unique(clusters)) <= set(ids)
        # LFP/spike timing is inconsistent in mouse 12; use observed spike span.
        # This is an approximate observation duration, not a verified acquisition interval.
        duration = float(times.max() - times.min())
        assert duration > 0
        order = np.argsort(clusters, kind='stable')
        sorted_ids, sorted_times = clusters[order], times[order]
        for cid, area, raw in zip(ids, areas, waves):
            lo = np.searchsorted(sorted_ids, cid, side='left')
            hi = np.searchsorted(sorted_ids, cid, side='right')
            train = np.sort(sorted_times[lo:hi])
            isi = np.diff(train)
            v = raw.astype(float) - np.median(raw[:20])
            trough = int(np.argmin(v))
            end = min(len(v), trough + 46)  # Search rebound within 1.5 ms.
            peak = trough + 1 + int(np.argmax(v[trough + 1:end])) if trough < 126 else 127
            ttp = (peak - trough) * 1000 / FS
            # Do not invert positive-dominant units into artificial narrow spikes.
            valid = bool(np.isfinite(v).all() and 20 < trough < 80
                         and -v[trough] > v.max() and v[peak] > 0 and peak < end - 1)
            half = v[trough] / 2
            left = np.flatnonzero(v[:trough] >= half)
            right = np.flatnonzero(v[trough + 1:] >= half) + trough + 1
            halfwidth = np.nan
            if len(left) and len(right):
                a, b = left[-1], right[0]
                l = a + (half - v[a]) / (v[a + 1] - v[a])
                r = b - 1 + (half - v[b - 1]) / (v[b] - v[b - 1])
                halfwidth = (r - l) * 1000 / FS
            rows.append(dict(mouse=int(folder.name), brain_area=int(area), cluster_id=int(cid),
                             n_spikes=len(train), duration_s=duration, firing_rate_Hz=len(train)/duration,
                             ttp_ms=ttp, halfwidth_ms=halfwidth, waveform_valid=valid,
                             isi_below_2ms_fraction=np.mean(isi < .002) if len(isi) else np.nan,
                             isi_below_6ms_fraction=np.mean(isi < .006) if len(isi) else np.nan,
                             cv2=np.mean(2*np.abs(np.diff(isi))/(isi[1:]+isi[:-1]+1e-15)) if len(isi)>1 else np.nan))
            waveforms.append(v / max(np.max(np.abs(v)), 1e-15))
    return pd.DataFrame(rows), np.array(waveforms)


def exact_p(d):
    observed = abs(d.mean())
    extreme = 0
    for start in range(0, 2**len(d), 4096):
        ids = np.arange(start, min(start+4096, 2**len(d)), dtype=np.uint64)
        signs = 2*((ids[:, None] >> np.arange(len(d), dtype=np.uint64)) & 1).astype(float)-1
        extreme += np.count_nonzero(abs((signs*d).mean(axis=1)) >= observed-1e-12)
    return extreme / 2**len(d)


def compare(units, flag):
    grouped = units.groupby(['mouse', 'brain_area'])[flag].agg(['sum','size','mean']).reset_index()
    paired = grouped.pivot(index='mouse', columns='brain_area', values='mean').reindex(columns=[1,2,3]).dropna()
    assert len(paired) >= 2
    v = paired.to_numpy(float)
    idx = np.random.default_rng(42).integers(0,len(v),size=(20_000,len(v)))
    boot = v[idx].mean(axis=1)
    area = pd.DataFrame({'brain_area':[1,2,3], 'mean_percent':v.mean(axis=0)*100,
                         'CI95_lower_percent':np.quantile(boot,.025,axis=0)*100,
                         'CI95_upper_percent':np.quantile(boot,.975,axis=0)*100,
                         'n_mice':len(v)})
    counts = units.groupby('brain_area')[flag].agg(n_putative_FS='sum', n_units='size').reset_index()
    area = area.merge(counts, on='brain_area')
    area['pooled_percent'] = 100*area.n_putative_FS/area.n_units
    rows=[]
    for i,j in combinations(range(3),2):
        d=v[:,j]-v[:,i]; bd=boot[:,j]-boot[:,i]
        rows.append(dict(contrast=f'Area {j+1} minus area {i+1}',difference_percentage_points=100*d.mean(),
                         CI95_lower_pp=100*np.quantile(bd,.025),CI95_upper_pp=100*np.quantile(bd,.975),p_exact=exact_p(d)))
    tests=pd.DataFrame(rows)
    p=tests.p_exact.to_numpy(); order=np.argsort(p); adjusted=np.empty(3)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(3,0,-1)))
    tests['p_Holm']=adjusted
    return area,tests,grouped,paired


def main():
    OUT.mkdir(exist_ok=True)
    units,waves=extract_units()
    valid=units.waveform_valid
    x=np.log(units.loc[valid,'ttp_ms'].to_numpy())[:,None]
    models={}
    with threadpool_limits(limits=1):
        for k in [1,2,3]:
            models[k]=GaussianMixture(k,random_state=42,n_init=10).fit(x)
    model=models[2]; narrow=int(np.argmin(model.means_.ravel()))
    units['narrow_probability']=np.nan
    units.loc[valid,'narrow_probability']=model.predict_proba(x)[:,narrow]
    units['putative_FS']=valid & (units.narrow_probability >= .5)
    units['FS_plus_rate']=units.putative_FS & (units.firing_rate_Hz >= 10)
    units['FS_high_confidence']=valid & (units.narrow_probability >= .8)
    units['rate_only_10Hz']=units.firing_rate_Hz >= 10
    grid=np.linspace(.1,1.2,11001)
    probability=model.predict_proba(np.log(grid)[:,None])[:,narrow]
    means=np.sort(np.exp(model.means_.ravel()))
    between=(grid>means[0]) & (grid<means[1])
    boundary=grid[between][np.argmin(abs(probability[between]-.5))]
    area,tests,recordings,paired=compare(units[valid], 'putative_FS')
    area.to_csv(OUT/'area_summary.csv',index=False)
    tests.to_csv(OUT/'paired_comparisons.csv',index=False)
    recordings.to_csv(OUT/'mouse_area_fractions.csv',index=False)
    sensitivity=[]
    variants=[('GMM_primary',units[valid],'putative_FS'),
              ('GMM_all_units_denominator',units,'putative_FS'),
              ('GMM_plus_rate_10Hz',units[valid],'FS_plus_rate'),
              ('GMM_probability_0.8',units[valid],'FS_high_confidence'),
              ('rate_only_10Hz',units,'rate_only_10Hz')]
    for threshold in [.23,.30,.35,.40,.45,.50]:
        flag=f'width_lt_{threshold}'
        units[flag]=valid & (units.ttp_ms < threshold)
        variants.append((flag,units[valid],flag))
    for name,subset,flag in variants:
        a,t,_,_=compare(subset,flag)
        a['method']=name; sensitivity.append(a)
        t.to_csv(OUT/f'comparisons_{name}.csv',index=False)
    sensitivity=pd.concat(sensitivity,ignore_index=True)
    sensitivity.to_csv(OUT/'sensitivity.csv',index=False)
    units.to_csv(OUT/'unit_features.csv',index=False)
    qc=units.groupby('brain_area').agg(total_units=('cluster_id','size'),valid_waveforms=('waveform_valid','sum'))
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for a,color in zip([1,2,3],['#3575b5','#dd8132','#459960']):
        sub=units[valid & (units.brain_area==a)]
        axes[0,0].hist(sub.ttp_ms,bins=np.arange(.05,1.26,1/30),density=True,alpha=.35,label=f'Area {a}',color=color)
        axes[0,1].scatter(sub.ttp_ms,sub.firing_rate_Hz,s=10,alpha=.45,label=f'Area {a}',color=color)
    axes[0,0].axvline(boundary,color='black',ls='--',label=f'GMM boundary {boundary:.3f} ms')
    axes[0,0].set(xlabel='Trough-to-peak duration (ms)',ylabel='Probability density'); axes[0,0].legend(fontsize=8)
    axes[0,1].set(xlabel='Trough-to-peak duration (ms)',ylabel='Firing rate (Hz)',yscale='log')
    for _,row in paired.iterrows(): axes[1,0].plot([1,2,3],100*row.to_numpy(),color='gray',alpha=.35,lw=.8)
    axes[1,0].errorbar(area.brain_area,area.mean_percent,yerr=[area.mean_percent-area.CI95_lower_percent,area.CI95_upper_percent-area.mean_percent],fmt='ko',capsize=5)
    axes[1,0].set(xticks=[1,2,3],xlabel='Brain area',ylabel='Putative FS (% valid units)',title='Equal mouse weights; paired mouse bootstrap 95% CI')
    for label,mask,color in [('Narrow',units.putative_FS.to_numpy(),'#c34c43'),('Broad',(valid & ~units.putative_FS).to_numpy(),'#3575b5')]:
        axes[1,1].plot((np.arange(128)-42)/30,np.median(waves[mask],axis=0),label=label,color=color)
    axes[1,1].set(xlabel='Time relative to sample 42 (ms)',ylabel='Normalized voltage',title='Median waveform (no additional alignment)'); axes[1,1].legend()
    fig.tight_layout();fig.savefig(OUT/'q7_fast_spiking.png',dpi=180);plt.close(fig)
    details={'sampling_rate_Hz':FS,'n_units':len(units),'n_valid':int(valid.sum()),'GMM_boundary_ms':float(boundary),
             'GMM_component_geometric_means_ms':np.exp(model.means_.ravel()).tolist(),
             'BIC':{k:float(m.bic(x)) for k,m in models.items()}}
    (OUT/'model_details.json').write_text(json.dumps(details,indent=2))
    report=f'''Q7: putative fast-spiking interneurons

Data documentation confirms 18 independent mice, three simultaneously recorded areas, 30 kHz waveforms, and waveform rows matching brain_area.npy cluster IDs. Area names are deliberately withheld.

Primary definition: two-component Gaussian mixture of log trough-to-peak duration pooled across areas, with short-duration component posterior >= 0.5. Boundary: {boundary:.4f} ms. Features use baseline subtraction (median first 20 samples) and rebound peak within 1.5 ms after the trough. Positive-dominant, edge-trough, absent-positive-rebound, and search-boundary waveforms are excluded from primary classification and denominator. QC is morphological only; no sorting quality metadata are available.

{qc.to_string()}

{area.to_string(index=False,float_format=lambda x:f'{x:.4f}')}

{tests.to_string(index=False,float_format=lambda x:f'{x:.5f}')}

Estimand: percentage of valid recorded units classified as putative FS, calculated separately in each mouse and area, then averaged equally across mice. This is not anatomical cells per volume. Pooled counts are descriptive only. CI: 20,000 paired mouse bootstrap resamples with seed 42. Tests: exact two-sided paired sign flips (2^18), Holm correction over three contrasts. Bootstrap CIs are pointwise. Sign-flip inference assumes symmetric mouse-level differences under the null. Classifier is held fixed during inference, so its uncertainty is not included.

Sensitivity includes widths <0.23, 0.30, 0.35, 0.40, 0.45, 0.50 ms, a stricter posterior, all mapped units as denominator (unclassifiable units conservatively counted as non-FS), narrow waveforms plus >=10 Hz, and rate-only >=10 Hz. Rate-only is exploratory and not a specific interneuron marker. Firing rates use the global observed spike span (maximum minus minimum spike time) per mouse as an approximate duration. Mouse 2 includes negative timestamps; mouse 12 has spikes beyond its LFP duration, so LFP durations are not used. These issues do not affect waveform classification. ISI and CV2 are supporting features; no unvalidated refractory exclusion is imposed. The mixture classification is exploratory; BIC comparison is in model_details.json, and two components do not prove two biological cell types.

References: https://academic.oup.com/brain/article/140/9/2355/4065263 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8491674/ . Extracellular narrow spikes support a putative classification, not confirmed inhibitory identity. Physical density and histological cell-type identity cannot be inferred from these files.
'''
    (OUT/'report.txt').write_text(report,encoding='utf-8')
    print(report)
    print('SENSITIVITY');print(sensitivity.pivot(index='method',columns='brain_area',values='mean_percent').round(3))
    return units,area,tests

if __name__=='__main__': main()
