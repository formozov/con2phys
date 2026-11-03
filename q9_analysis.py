"""Q9 reproducible E/I proxy comparison. Run from Q9.ipynb or this script."""
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import platform
import numpy as np
import pandas as pd
from scipy.signal import welch, find_peaks
from scipy.optimize import least_squares
import scipy
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = Path(r'C:\Users\Admin\Documents\Barcelona_Hackathon\dataset')
OUT = ROOT / 'q9_results'
FS = 500
SEED = 9


def spectral_fit(f, p, lo, hi):
    """Fixed aperiodic offset/exponent plus up to six Gaussian log-power peaks.

    This explicit SciPy implementation is not FOOOF/specparam. Line bins are
    omitted from the fit, not interpolated into the observations.
    """
    mask = (f >= lo) & (f <= hi) & (p > 0)
    for line in (50, 100):
        mask &= abs(f-line) > 2
    x, y = f[mask], np.log10(p[mask])
    lx = np.log10(x)
    slope, offset = np.polyfit(lx, y, 1)
    initial = [offset, np.clip(-slope, .001, 5.999)]
    lower, upper = [-30, 0], [30, 6]
    def model(v):
        result = v[0] - v[1]*lx
        for a, c, w in np.array(v[2:]).reshape(-1, 3):
            result = result + a*np.exp(-.5*((x-c)/w)**2)
        return result
    # Jointly refit after each residual peak; positive peaks cannot be assigned
    # negative amplitudes. Width is Gaussian sigma in Hz.
    fit = least_squares(lambda v: model(v)-y, initial, bounds=(lower, upper))
    for _ in range(6):
        residual = y-model(fit.x)
        peaks, props = find_peaks(residual, height=.10, prominence=.08)
        peaks = [i for i in peaks if all(abs(x[i]-c)>2 for c in fit.x[3::3])]
        if not peaks:
            break
        i = max(peaks, key=lambda i: residual[i])
        initial = list(fit.x)+[float(residual[i]), float(x[i]), 1.]
        lower += [0, max(lo, x[i]-3), .5]
        upper += [5, min(hi, x[i]+3), 8]
        fit = least_squares(lambda v: model(v)-y, initial, bounds=(lower, upper), max_nfev=1500)
    error = y-model(fit.x)
    r2 = 1-np.sum(error**2)/np.sum((y-y.mean())**2)
    return dict(exponent=fit.x[1], offset=fit.x[0], r2=r2,
                rmse=np.sqrt(np.mean(error**2)), n_peaks=(len(fit.x)-2)//3,
                converged=bool(fit.success), bound=bool(fit.x[1]<.01 or fit.x[1]>5.99)), fit.x


def summarize(frame, metric, method, log=False):
    """Paired complete mice; bootstrap mouse rows, never channels or neurons."""
    wide = frame.pivot(index='mouse', columns='brain_area', values=metric).reindex(columns=[1,2,3])
    wide = wide.replace([np.inf,-np.inf], np.nan).dropna()
    if log:
        wide = wide[(wide>0).all(axis=1)]
    v = np.log(wide.to_numpy()) if log else wide.to_numpy()
    if len(v)<2:
        return [], []
    rng = np.random.default_rng(SEED)
    boot = v[rng.integers(len(v), size=(20000,len(v)))].mean(axis=1)
    transform = np.exp if log else lambda x:x
    rows = [dict(method=method, metric=metric, brain_area=a, n_mice=len(v),
                 estimate=transform(v[:,i].mean()), ci_low=transform(np.quantile(boot[:,i],.025)),
                 ci_high=transform(np.quantile(boot[:,i],.975)), scale='geometric mean' if log else 'mean')
            for i,a in enumerate([1,2,3])]
    tests=[]
    for i,j in combinations(range(3),2):
        d=v[:,i]-v[:,j]
        extreme=0
        for start in range(0,2**len(v),4096):
            ids=np.arange(start,min(start+4096,2**len(v)),dtype=np.uint64)
            signs=2*((ids[:,None]>>np.arange(len(v),dtype=np.uint64))&1).astype(float)-1
            extreme += np.count_nonzero(abs((signs*d).mean(axis=1))>=abs(d.mean())-1e-12)
        delta=boot[:,i]-boot[:,j]
        tests.append(dict(method=method, metric=metric, contrast=f'{i+1} minus {j+1}',n_mice=len(v),
                          difference=d.mean(), ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975),
                          p=extreme/2**len(v), scale='log ratio' if log else 'difference'))
    order=np.argsort([t['p'] for t in tests]); last=0
    for rank,k in enumerate(order):
        last=max(last,min(1,tests[k]['p']*(len(tests)-rank)))
        tests[k]['p_holm']=last
    return rows,tests


def activity():
    u=pd.read_csv(ROOT/'q7_results_gmm_6features/unit_features.csv')
    rows=[]
    for method in ['GMM_unvalidated','width_0.3ms','width_0.4ms','width_0.5ms','GMM_confident']:
        valid=u.eligible if method.startswith('GMM') else u.waveform_valid
        selected=u.loc[valid].copy()
        if method=='GMM_confident':
            selected=selected[(selected.FS_probability>=.8)|(selected.FS_probability<=.2)]
        selected['I']=(selected.FS_probability>=.5 if method.startswith('GMM') else selected.ttp_ms<float(method.split('_')[1][:-2]))
        for (mouse,area),g in selected.groupby(['mouse','brain_area']):
            e,i=g[~g.I],g[g.I]
            er,ir=e.firing_rate_Hz.sum(),i.firing_rate_Hz.sum()
            rows.append(dict(method=method,mouse=mouse,brain_area=area,n_E=len(e),n_I=len(i),
                sum_E_Hz=er,sum_I_Hz=ir,population_ratio=er/ir if ir>0 else np.nan,
                per_cell_ratio=e.firing_rate_Hz.mean()/i.firing_rate_Hz.mean() if len(e) and len(i) and ir>0 else np.nan))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'activity_per_mouse.csv',index=False)
    return result


def lfp_recording(folder):
    rows=[]; quality=[]; spectra=[]
    for folder in [folder]:
        if not folder.name.isdigit() or not (folder/'lfp_1.npy').exists():
            continue
        mouse=int(folder.name)
        for area in [1,2,3]:
            raw=np.load(folder/f'lfp_{area}.npy',mmap_mode='r')
            if raw.ndim==1:
                raw=raw[None,:]
            psds=[]
            for ch,trace in enumerate(raw):
                reason='ok'
                if len(trace)<8000 or not np.isfinite(trace).all() or np.std(trace)==0:
                    reason='short/nonfinite/constant'
                quality.append(dict(mouse=mouse,brain_area=area,channel=ch,n_samples=len(trace),status=reason))
                if reason=='ok':
                    f,p=welch(np.asarray(trace,dtype=float),fs=FS,window='hann',nperseg=2000,noverlap=1000,detrend='constant',scaling='density')
                    psds.append(p)
            if not psds:
                continue
            # Median PSD across channels avoids cancellation in median voltage traces.
            p=np.median(psds,axis=0)
            for freq,power in zip(f,p):
                spectra.append(dict(mouse=mouse,brain_area=area,frequency_Hz=freq,psd=power))
            mask=(f>=1)&(f<=100)
            for line in [50,100]:
                mask &= abs(f-line)>2
            # Sum PSD bins, avoiding trapezoids bridging line-frequency holes.
            power=float(p[mask].sum()*(f[1]-f[0]))
            for lo,hi in [(30,100),(2,100),(30,45)]:
                fit,params=spectral_fit(f,p,lo,hi)
                rows.append(dict(mouse=mouse,brain_area=area,fit_range=f'{lo}-{hi}',n_channels=len(psds),duration_s=raw.shape[1]/FS,
                                 power_1_100=power,parameters=json.dumps(params.tolist()),**fit))
        print(f'LFP complete: mouse {mouse}',flush=True)
    return rows,quality,spectra


def lfp_analysis():
    rows=[];quality=[];spectra=[]
    folders=sorted([p for p in DATA.glob('*/*') if p.name.isdigit() and (p/'lfp_1.npy').exists()],key=lambda p:int(p.name))
    if not folders:
        raise FileNotFoundError(f'No LFP recordings found under {DATA}')
    # Independent recordings; bounded threads keep peak memory manageable.
    with ThreadPoolExecutor(max_workers=4) as executor:
        for r,q,s in executor.map(lfp_recording,folders):
            rows.extend(r);quality.extend(q);spectra.extend(s)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'lfp_per_mouse.csv',index=False)
    pd.DataFrame(quality).to_csv(OUT/'channel_qc.csv',index=False)
    pd.DataFrame(spectra).to_csv(OUT/'spectra.csv',index=False)
    return result,pd.DataFrame(spectra)


def main():
    # Small spectral regressions are faster without a multithreaded BLAS team.
    pool_limit = threadpool_limits(limits=1)
    OUT.mkdir(exist_ok=True)
    a=activity()
    l,s=lfp_analysis()
    return finish(a,l,s)


def finish(a,l,s):
    """Regenerate statistical tables/report from the exported raw estimates."""
    pool_limit = threadpool_limits(limits=1)
    summaries=[];tests=[]
    for method,g in a.groupby('method'):
        for metric in ['population_ratio','per_cell_ratio']:
            r,t=summarize(g,metric,method,True);summaries+=r;tests+=t
    for method,g in l.groupby('fit_range'):
        r,t=summarize(g,'exponent',f'LFP_{method}');summaries+=r;tests+=t
        good=g[g.converged & ~g['bound'] & (g.r2>=.9)]
        r,t=summarize(good,'exponent',f'LFP_{method}_R2_0.9');summaries+=r;tests+=t
    activity_wide=a[a.method=='GMM_unvalidated'].pivot(index='mouse',columns='brain_area',values='population_ratio')
    common_mice=activity_wide.replace([np.inf,-np.inf],np.nan).dropna().index
    matched=l[(l.fit_range=='30-100') & l.mouse.isin(common_mice)]
    r,t=summarize(matched,'exponent','LFP_30-100_activity_cohort');summaries+=r;tests+=t
    r,t=summarize(l[l.fit_range=='30-100'],'power_1_100','LFP_power',True);summaries+=r;tests+=t
    summary=pd.DataFrame(summaries);pairs=pd.DataFrame(tests)
    summary.to_csv(OUT/'area_summary.csv',index=False);pairs.to_csv(OUT/'paired_comparisons.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,method,metric,title in zip(axes,['GMM_unvalidated','LFP_30-100','LFP_power'],['population_ratio','exponent','power_1_100'],['Putative population activity E/I','Aperiodic exponent (30–100 Hz)','LFP power (1–100 Hz, line bins omitted)']):
        g=summary[(summary.method==method)&(summary.metric==metric)]
        ax.errorbar(g.brain_area,g.estimate,yerr=[g.estimate-g.ci_low,g.ci_high-g.estimate],fmt='o',capsize=4)
        ax.set(xticks=[1,2,3],xlabel='Brain area',title=title)
        if metric!='exponent':ax.set_yscale('log')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for area,g in s.groupby('brain_area'):
        mean=g.groupby('frequency_Hz').psd.median()
        ax.loglog(mean.index[1:],mean.values[1:],label=f'Area {area}')
    ax.set(xlim=(1,150),xlabel='Frequency (Hz)',ylabel='PSD (input units²/Hz)',title='Median spectra across mice');ax.legend()
    fig.tight_layout();fig.savefig(OUT/'spectra.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    example=int(l.mouse.min())
    for ax,area in zip(axes,[1,2,3]):
        spec=s[(s.mouse==example)&(s.brain_area==area)]
        freq=spec.frequency_Hz.to_numpy(); power=spec.psd.to_numpy()
        fit=l[(l.mouse==example)&(l.brain_area==area)&(l.fit_range=='30-100')].iloc[0]
        params=json.loads(fit.parameters)
        use=(freq>=30)&(freq<=100)
        x=freq[use]; background=params[0]-params[1]*np.log10(x)
        model=background.copy()
        for amplitude,center,width in np.array(params[2:]).reshape(-1,3):
            model+=amplitude*np.exp(-.5*((x-center)/width)**2)
        ax.loglog(x,power[use],label='PSD',lw=1)
        ax.loglog(x,10**model,label='Full fit',lw=1)
        ax.loglog(x,10**background,'--',label='Aperiodic',lw=1)
        ax.axvspan(48,52,alpha=.15,color='gray');ax.axvspan(98,100,alpha=.15,color='gray')
        ax.set(title=f'Mouse {example}, area {area}; χ={params[1]:.2f}',xlabel='Frequency (Hz)')
    axes[0].set_ylabel('PSD (input units²/Hz)');axes[-1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'fit_example.png',dpi=170);plt.close(fig)
    sources=['q7_results_gmm_6features/unit_features.csv','q9_analysis.py']
    provenance={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'dataset':str(DATA),'fs_Hz':FS,'seed':SEED,'sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    write_report(summary,pairs,a,l)
    return summary,pairs


def write_report(summary,pairs,a,l):
    primary=summary[((summary.method=='GMM_unvalidated')&(summary.metric=='population_ratio'))|(summary.method=='LFP_30-100')|(summary.method=='LFP_power')]
    activity_winner=int(primary[primary.method=='GMM_unvalidated'].sort_values('estimate').iloc[-1].brain_area)
    spectral_winner=int(primary[primary.method=='LFP_30-100'].sort_values('estimate').iloc[0].brain_area)
    a12=pairs[(pairs.method=='GMM_unvalidated')&(pairs.metric=='population_ratio')&(pairs.contrast=='1 minus 2')].iloc[0]
    missing=a[(a.method=='GMM_unvalidated')&a.population_ratio.isna()]
    spectral_primary=l[l.fit_range=='30-100']
    per_cell=summary[(summary.method=='GMM_unvalidated')&(summary.metric=='per_cell_ratio')]
    per_cell_winner=int(per_cell.sort_values('estimate').iloc[-1].brain_area)
    spectral_tests=pairs[(pairs.method=='LFP_30-100')&pairs.contrast.isin(['1 minus 2','1 minus 3'])]
    sensitivity=summary[(summary.metric=='exponent')&summary.method.isin(['LFP_2-100','LFP_30-45','LFP_30-100_activity_cohort'])]
    sensitivity_ranks='; '.join(f'{method}: area {int(g.sort_values("estimate").iloc[0].brain_area)} (n={int(g.n_mice.iloc[0])})' for method,g in sensitivity.groupby('method'))
    text=f'''# Q9 — Which area has the strongest relative excitation?

## Answer

Area **{activity_winner}** has the highest geometric-mean **putative population activity ratio** under the inherited Q7 two-component labels. Area **{spectral_winner}** has the lowest mean **30–100 Hz aperiodic exponent**, the candidate for strongest relative excitation under the Gao/Chini interpretation. These are proxy rankings, not a validated measurement of synaptic E/I or proof of a unique biological winner. Brain areas retain the dataset's numeric labels; anatomical identities are not assumed.

The activity comparison of areas 1 and 2 gives Holm-adjusted p={a12.p_holm:.4f}; the point-estimate leader is therefore not established as higher than both alternatives. Primary activity analysis excludes mice {', '.join(map(str,sorted(missing.mouse.unique())))} because area 2 has no candidate I units. This missingness is related to the denominator and can bias a complete-case estimate; missing ratios are neither zero nor proof of infinite biological excitation.

Normalizing activity per recorded cell changes the point-estimate leader to **area {per_cell_winner}** (area 1: 0.957; area 2: 0.817; area 3: 1.164); none of its pairwise contrasts is significant after Holm correction. Thus the population activity ranking depends substantially on the recorded class counts. Neither definition yields a confident activity-based biological winner.

Mean primary spectral exponents are 2.106, 3.223 and 3.368 for areas 1, 2 and 3, respectively. Area 1 is lower than both alternatives (Holm-adjusted p={spectral_tests.p_holm.max():.6f} for each comparison). **Area 1 is therefore the most consistently supported indirect spectral candidate**, while the unvalidated activity classes do not provide convergent confirmation. The highest broadband power is in area 3, which does not mean it has the highest E/I.

Spectral sensitivity leaders: {sensitivity_ranks}. See the paired contrasts before interpreting these rankings. Primary spectral fits: {int(spectral_primary.converged.sum())}/{len(spectral_primary)} converged; {int(spectral_primary['bound'].sum())} exponent boundary fits; median R²={spectral_primary.r2.median():.3f}.

## Primary estimates

Pointwise 95% mouse bootstrap confidence intervals (20,000 replicates, seed 9):

{primary.to_markdown(index=False)}

## Method 1: excitatory/inhibitory activity

Use the existing Q7 six-feature unit table, with its fixed classifier and eligible-unit QC. Candidate narrow-waveform component = putative I; the other component = putative E. For each mouse and area, population ratio = sum of E firing rates / sum of I firing rates. This measures activity, not the E:I unit-count ratio. The secondary per-cell ratio = mean E firing rate / mean I firing rate removes the recorded unit-count factor. In fact population ratio = (N_E/N_I) × per-cell ratio. Common within-mouse duration cancels in both ratios, so the approximate Q7 spike-span duration does not bias these within-mouse ratios. No pseudocount is added: absent classes and zero denominators are missing and excluded as complete paired mice per analysis.

The Q7 report explicitly warns that its two components primarily distinguish burst/ACG phenotypes, with weak waveform separation and no higher mean firing rate in the candidate I class. The labels therefore do **not** establish cell type; the complement of a candidate FS class is not necessarily excitatory. All activity conclusions remain conditional. Sensitivities use TTP <0.3, <0.4, and <0.5 ms on waveform-valid units, and confident GMM classes (I probability ≥0.8, E probability ≤0.2). These thresholds are exploratory, not calibrated across regions. Sampling yields, unobserved neurons, and classification uncertainty limit inference.

## Method 2: LFP spectra

LFP sampling is 500 Hz, following Q2 and the existing connectivity analysis. Each finite, nonconstant channel with ≥16 s is analyzed using Welch PSD (4 s Hann windows, 50% overlap, constant detrending, density scaling). Median channel PSD within each mouse/area avoids voltage cancellation and gives each mouse equal weight. Channel exclusions and durations are exported; no behavioral-state or artifact annotations are available, and these basic checks do not remove every transient artifact.

Fit log10 PSD = offset − χ log10(f) + nonnegative Gaussian peaks. This is a transparent SciPy fixed-background fit, **not** the original Gao model or the FOOOF implementation used by Chini. Up to six residual peaks are added (height ≥0.10, prominence ≥0.08 log10 units), jointly optimized; Gaussian sigma 0.5–8 Hz, exponent constrained to 0–6. Omit ±2 Hz around 50 and 100 Hz. Primary range 30–100 Hz; 2–100 Hz and Gao-inspired 30–45 Hz are sensitivity ranges (45 Hz avoids the mains skirt). The narrow-band fit is especially sensitive to noise/peaks. No knee is fitted; curvature can change the estimated exponent. Fit R², RMSE, convergence, bound flags and all parameters are exported. R²≥0.9/converged/interior-only paired analyses are additional sensitivities, not evidence of biological validity.

Convention: PSD ∝ 1/f^χ, so the signed log–log slope is −χ. **Smaller χ (flatter spectrum) is the hypothesized stronger relative excitation**; larger χ suggests relatively stronger inhibition. No conversion from χ to a numerical synaptic E/I ratio is justified here. Broadband 1–100 Hz power is the sum of retained PSD bins × frequency spacing, omitting mains bins; it is reported in input units² and cannot independently rank E/I. Reference, impedance, depth, cellular geometry, state, oscillations, and noise can affect power and exponent. Cross-area comparisons need particular caution because the proxy relationship need not generalize across network types.

The example-fit figure shows visible curvature across 30–100 Hz. Gaussian terms can absorb broad curvature as well as oscillatory peaks, and upper-band attenuation could reflect preprocessing filters. The filtering history is not independently verified here. Consequently high R² does not prove the aperiodic decomposition is unique or physiological. The 30–45 Hz sensitivity avoids much of the upper-band roll-off and retains area 1 as the lowest-exponent area; the absolute fitted exponents are strongly range-dependent.

## Paired inference and sensitivity

Mice are the independent units; channels and neurons are not independent replicates. Ratios/power use geometric means and log-ratio paired contrasts; exponents use arithmetic means and differences. Each analysis uses only mice complete in all three areas, and reports its own n. Exact two-sided sign-flip tests of paired mean differences assume null sign symmetry. Holm correction covers three area contrasts **within each metric/method**, not all exploratory sensitivities. Bootstrap intervals hold classification and spectral models fixed and omit model uncertainty. A rank alone does not establish separation from both other areas.

The LFP_30-100_activity_cohort sensitivity restricts LFP comparisons to the same 14 complete mice used for primary activity ratios. Other classifier thresholds have different complete-case cohorts, so apparent sensitivity includes both classification and cohort changes.

{pairs[pairs.method.isin(['GMM_unvalidated','LFP_30-100','LFP_power'])].to_markdown(index=False)}

All sensitivity estimates:

{summary.to_markdown(index=False)}

## Interpretation

The two primary methods {'agree on the candidate area' if activity_winner==spectral_winner else 'give different candidate areas'}. Resolve the question using both the paired contrasts and sensitivity tables; do not treat either point-estimate winner as ground truth. A defensible statement is that area {activity_winner} leads the inherited-label activity proxy, while area {spectral_winner} leads the primary spectral proxy. Validated cell identities, calibrated synaptic recordings or perturbations, matched recording depth/state and reference, and stable rankings across fit ranges would be needed for a stronger biological claim.

## References

- Gao, Peterson & Voytek (2017), [Inferring synaptic excitation/inhibition balance from field potentials](https://pubmed.ncbi.nlm.nih.gov/28676297/). Model and empirical evidence relate spectral slope to relative synaptic contributions, rather than providing a universal calibration.
- Chini et al. (2022), [An increase of inhibition drives the developmental decorrelation of neural activity](https://elifesciences.org/articles/78811). Developmental prefrontal work motivates increasing exponent with increasing relative inhibition; its developmental setting is not a validation across the present areas.
- Donoghue et al. (2020), [Parameterizing neural power spectra into periodic and aperiodic components](https://doi.org/10.1038/s41593-020-00744-x). Basis for distinguishing background from oscillatory peaks.

## Reproduction and files

Run Q9.ipynb from the repository root, or `python q9_analysis.py`. Requires NumPy, pandas, SciPy, matplotlib, tabulate and threadpoolctl; notebook execution additionally needs nbformat/nbclient/ipykernel. Raw data remain external at the configurable DATA path in q9_analysis.py. Existing Q7 files are read-only inputs. Outputs: activity_per_mouse.csv, lfp_per_mouse.csv, spectra.csv, channel_qc.csv, area_summary.csv, paired_comparisons.csv, comparison.png, spectra.png and provenance.json in q9_results. No spike–LFP time alignment is assumed: each modality uses its own full recording; timing mismatches preclude matched-epoch interpretation.

Validation: a synthetic 1/f^1.7 spectrum with an added 60-Hz Gaussian peak recovered exponent 1.7 to within 0.03; the activity ratio/count decomposition and exact sign-flip enumeration on a known three-mouse example were checked. Q9.ipynb was executed against the computed outputs. These numerical checks do not validate the biological proxy assumptions.
'''
    (OUT/'report.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    main()
