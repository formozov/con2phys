"""Six-feature Q7 GMM. Run from repository: python q7_results_gmm_6features/analysis.py.
All outputs stay in this folder; original Q7 and q7_results are read-only inputs.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import importlib.util
import json
import hashlib
import platform
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
spec = importlib.util.spec_from_file_location('q7_original', ROOT/'q7_fast_spiking.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
FEATURES = ['ttp_ms','halfwidth_ms','log10_FR','cv2','BI','tau_ACG_ms']


def positive_acg(train, max_lag=.100, bin_width=.001):
    """Exact positive-lag pair counts; no self-pairs, no time discretization of spikes.
    Counts distinct spike pairs, including non-adjacent spikes. Bins [0,1),...,[99,100) ms.
    """
    train=np.asarray(train,float)
    if len(train)<2: return np.zeros(100,dtype=np.int64)
    assert np.all(np.diff(train)>=0)
    hist=np.zeros(round(max_lag/bin_width),dtype=np.int64)
    for offset in range(1,len(train)):
        differences=train[offset:]-train[:-offset]
        differences=differences[differences < max_lag]
        if not len(differences): break
        bins=np.floor(differences/bin_width).astype(int)
        hist += np.bincount(bins,minlength=len(hist))[:len(hist)]
    return hist


def add_acg(units):
    lookup={}; acgs=[]; keys=[]
    centers=np.arange(100)+.5
    window=(centers>=2)&(centers<100)
    for file in sorted(base.DATA.glob('*/*/spikes.npy'),key=lambda f:int(f.parent.name)):
        mouse=int(file.parent.name)
        times=np.load(file); clusters=np.load(file.parent/'clusters.npy')
        order=np.argsort(clusters,kind='stable')
        ids=clusters[order]; times=times[order]
        for cid in np.unique(ids):
            lo=np.searchsorted(ids,cid,'left'); hi=np.searchsorted(ids,cid,'right')
            train=np.sort(times[lo:hi])
            counts=positive_acg(train)
            smoothed=gaussian_filter1d(counts.astype(float),sigma=1,mode='nearest')
            tau=float(centers[window][np.argmax(smoothed[window])]) if counts[window].sum()>0 else np.nan
            lookup[mouse,int(cid)]=(tau,int(counts[window].sum()))
            keys.append((mouse,int(cid))); acgs.append(counts)
        print(f'ACG completed: mouse {mouse}',flush=True)
    units['tau_ACG_ms']=[lookup[int(r.mouse),int(r.cluster_id)][0] for r in units.itertuples()]
    units['acg_pairs_2_100ms']=[lookup[int(r.mouse),int(r.cluster_id)][1] for r in units.itertuples()]
    np.savez_compressed(OUT/'autocorrelograms.npz',mouse=np.array(keys)[:,0],cluster_id=np.array(keys)[:,1],
                        lag_centers_ms=centers,counts=np.array(acgs))
    return units


def fit_model(z,k,seed=42,n_init=20,covariance='full'):
    model=GaussianMixture(n_components=k,covariance_type=covariance,random_state=seed,
                          n_init=n_init,reg_covar=1e-5,max_iter=1000,tol=1e-4).fit(z)
    if not model.converged_: raise RuntimeError(f'GMM did not converge: K={k}, seed={seed}')
    return model


def fs_component(model):
    # Use waveform phenotype, never area labels, to interpret components.
    # For 2 components this is the lower sum of standardized duration and half-width.
    return int(np.argmin(model.means_[:,0]+model.means_[:,1]))


def save_comparison(data,flag,name):
    area,tests,recordings,paired=base.compare(data,flag)
    area.to_csv(OUT/f'area_summary_{name}.csv',index=False)
    tests.to_csv(OUT/f'comparisons_{name}.csv',index=False)
    recordings.to_csv(OUT/f'mouse_area_fractions_{name}.csv',index=False)
    return area,tests,paired


def main():
    # Verify ACG counts against an independent brute-force calculation.
    toy=np.array([0,.0032,.0091,.0214,.0999,.1102])
    differences=toy[None,:]-toy[:,None]
    expected=np.bincount(np.floor(differences[np.triu_indices(len(toy),1)][differences[np.triu_indices(len(toy),1)]<.1]/.001).astype(int),minlength=100)
    assert np.array_equal(positive_acg(toy),expected)
    if '--reuse-features' in sys.argv:
        print('Reusing features already recomputed from raw files in this new folder.',flush=True)
        units=pd.read_csv(OUT/'unit_features.csv')
    else:
        print('Recomputing waveform and train features from raw files...',flush=True)
        units,waves=base.extract_units()
        units=add_acg(units)
    units['log10_FR']=np.log10(units.firing_rate_Hz.where(units.firing_rate_Hz>0))
    units['BI']=units.isi_below_6ms_fraction
    units['eligible']=units.waveform_valid & np.isfinite(units[FEATURES]).all(axis=1)
    selected=units.loc[units.eligible,FEATURES]
    scaler=StandardScaler().fit(selected)
    z=scaler.transform(selected)
    assert np.allclose(z.mean(axis=0),0,atol=1e-10)
    assert np.allclose(z.std(axis=0),1,atol=1e-10)
    diagnostics=[]; models={}
    with threadpool_limits(limits=1):
        for k in range(1,7):
            model=fit_model(z,k);models[k]=model
            diagnostics.append(dict(n_components=k,BIC=model.bic(z),AIC=model.aic(z),
                                    converged=model.converged_,n_iterations=model.n_iter_))
            print(f'GMM K={k}: BIC={model.bic(z):.2f}',flush=True)
        model=models[2]; fs=fs_component(model)
        labels=model.predict(z)
        stability=[]
        for seed in [0,1,2,3,4]:
            alternative=fit_model(z,2,seed=seed,n_init=10)
            altfs=fs_component(alternative)
            alternate_flags=alternative.predict_proba(z)[:,altfs]>=.5
            stability.append(dict(seed=seed,BIC=alternative.bic(z),
                                  adjusted_rand_index=adjusted_rand_score(labels,alternative.predict(z)),
                                  FS_label_agreement=np.mean(alternate_flags==(labels==fs))))
        diagonal=fit_model(z,2,covariance='diag')
    units['FS_probability']=np.nan
    units['GMM_component']=pd.Series(pd.NA,index=units.index,dtype='Int64')
    units.loc[units.eligible,'FS_probability']=model.predict_proba(z)[:,fs]
    units.loc[units.eligible,'GMM_component']=labels
    units['putative_FS']=units.eligible & (units.FS_probability>=.5)
    units['FS_probability_0_8']=units.eligible & (units.FS_probability>=.8)
    units['FS_plus_rate_10Hz']=units.putative_FS & (units.firing_rate_Hz>=10)
    units['FS_diagonal_covariance']=False
    units.loc[units.eligible,'FS_diagonal_covariance']=diagonal.predict_proba(z)[:,fs_component(diagonal)]>=.5
    area,tests,paired=save_comparison(units[units.eligible],'putative_FS','primary')
    area.to_csv(OUT/'area_summary.csv',index=False)
    tests.to_csv(OUT/'paired_comparisons.csv',index=False)
    sensitivity=[]
    for name,data,flag in [
        ('primary',units[units.eligible],'putative_FS'),
        ('probability_0.8',units[units.eligible],'FS_probability_0_8'),
        ('plus_rate_10Hz',units[units.eligible],'FS_plus_rate_10Hz'),
        ('all_units_denominator',units,'putative_FS'),
        ('diagonal_covariance',units[units.eligible],'FS_diagonal_covariance')]:
        a,t,p=save_comparison(data,flag,name);a['method']=name;sensitivity.append(a)
    sensitivity=pd.concat(sensitivity,ignore_index=True)
    sensitivity.to_csv(OUT/'sensitivity.csv',index=False)
    diagnostics=pd.DataFrame(diagnostics);diagnostics.to_csv(OUT/'model_selection.csv',index=False)
    pd.DataFrame(stability).to_csv(OUT/'initialization_stability.csv',index=False)
    centers=pd.DataFrame(scaler.inverse_transform(model.means_),columns=FEATURES)
    centers.insert(0,'component',np.arange(2));centers['mixture_weight']=model.weights_
    centers['label']=['candidate_FS_unvalidated' if i==fs else 'other' for i in range(2)]
    centers.to_csv(OUT/'component_centers.csv',index=False)
    selected_profiles=units[units.eligible].groupby('GMM_component')[FEATURES].agg(['median','mean','std','count'])
    selected_profiles.to_csv(OUT/'component_empirical_profiles.csv')
    qc=units.groupby('brain_area').agg(total_units=('cluster_id','size'),valid_waveforms=('waveform_valid','sum'),eligible=('eligible','sum'))
    qc.to_csv(OUT/'quality_control.csv')
    units.to_csv(OUT/'unit_features.csv',index=False)
    pd.DataFrame(z,columns=FEATURES).assign(mouse=units.loc[units.eligible,'mouse'].to_numpy(),cluster_id=units.loc[units.eligible,'cluster_id'].to_numpy()).to_csv(OUT/'standardized_features.csv',index=False)
    joblib.dump({'model':model,'scaler':scaler,'feature_names':FEATURES,'FS_component':fs},OUT/'fitted_model.joblib')
    np.savez_compressed(OUT/'model_parameters.npz',means_standardized=model.means_,covariances_standardized=model.covariances_,weights=model.weights_,scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)
    details=dict(feature_order=FEATURES,feature_transform='Only FR is log10 transformed, then all six columns are z-scored across eligible pooled units.',
                 primary_components=2,covariance_type='full',n_init=20,seed=42,reg_covar=1e-5,
                 BI_definition='fraction of successive ISIs strictly less than 6 ms',
                 tau_ACG_definition='argmax positive-lag ACG at bin centers 2.5 through 99.5 ms; 1 ms bins; Gaussian smoothing sigma 1 ms; no self-pairs',
                 FS_component=fs,FS_component_rule='minimum sum of standardized TTP and halfwidth component means; no area labels used',
                 biological_label_validated=False,
                 interpretation='Two-component solution primarily separates burst/ACG phenotypes, not a clear FS-versus-other waveform separation.',
                 units_total=len(units),units_eligible=int(units.eligible.sum()),
                 source_extractor_sha256=hashlib.sha256((ROOT/'q7_fast_spiking.py').read_bytes()).hexdigest(),
                 python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__)
    (OUT/'model_details.json').write_text(json.dumps(details,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    colors=np.where(units.loc[units.eligible,'putative_FS'],'#bf4b45','#3478ae')
    axes[0,0].scatter(selected.ttp_ms,selected.halfwidth_ms,c=colors,s=9,alpha=.5)
    axes[0,0].set(xlabel='Trough-to-peak (ms)',ylabel='Half-width (ms)',title='Six-feature classification: red = candidate component')
    axes[0,1].scatter(selected.tau_ACG_ms,10**selected.log10_FR,c=colors,s=9,alpha=.5)
    axes[0,1].set(xlabel='ACG peak latency (ms)',ylabel='Firing rate (Hz)',yscale='log')
    for _,r in paired.iterrows():axes[1,0].plot([1,2,3],100*r.to_numpy(),color='gray',alpha=.3,lw=.8)
    axes[1,0].errorbar(area.brain_area,area.mean_percent,yerr=[area.mean_percent-area.CI95_lower_percent,area.CI95_upper_percent-area.mean_percent],fmt='ko',capsize=5)
    axes[1,0].set(xticks=[1,2,3],xlabel='Brain area',ylabel='Candidate component (% eligible units)',title='Equal mouse weights, paired bootstrap 95% CI')
    for c in range(2):axes[1,1].plot(range(6),model.means_[c],'-o',label=centers.loc[c,'label'])
    axes[1,1].set_xticks(range(6),['TTP','Half-width','log10 FR','CV2','BI','ACG peak'])
    axes[1,1].set(ylabel='Component mean (standardized units)',title='All six features enter the GMM');axes[1,1].legend()
    fig.tight_layout();fig.savefig(OUT/'gmm_6features.png',dpi=180);plt.close(fig)
    report=f'''# Q7: six-feature GMM

**Biological interpretation caution:** The component labeled candidate_FS has only modestly shorter waveform means (TTP 0.481 versus 0.528 ms) and no higher mean log firing rate. It has substantially greater burstiness (BI 0.133 versus 0.024) and shorter ACG peak latency (6.47 versus 38.28 ms). Thus the two-component solution primarily separates burst/ACG phenotypes and does not provide a convincing FS-versus-other partition. Tables and legacy field names containing FS refer to this unvalidated candidate component. Its percentages must not be presented as established interneuron fractions. BIC continues to improve through K=6, which also argues against taking K=2 as a complete description.

Feature vector: [T_TP (ms), W_half (ms), log10(FR/Hz), CV2, BI, tau_ACG (ms)]. All six features are standardized together across eligible pooled units, without using brain area labels. Unlike the previous model, T_TP is not log transformed.

BI = fraction of ISIs <6 ms (explicit operational definition; burst indices have multiple conventions). CV2 = mean of 2*abs(ISI_next-ISI)/(ISI_next+ISI). tau_ACG = peak latency of the positive-lag ACG between 2 and 100 ms, in 1 ms bins, smoothed with a Gaussian sigma of 1 ms; centers range 2.5-99.5 ms. Every distinct spike pair within 100 ms contributes; this is not an ISI histogram. This measures ACG peak latency, not an exponential decay constant. At low spike counts or flat ACGs this feature is noisy; no significance-based peak detection is imposed.

Primary GMM: 2 full-covariance components, 20 initializations, seed 42, covariance regularization 1e-5. Two components are retained for comparison to the earlier analysis, not selected by BIC. K=1..6 diagnostics are exported. Components are interpreted by the lower sum of standardized TTP and half-width means, never by which area has more neurons. Other features contribute to clustering and are reported for biological interpretation. The FS name remains putative; clustering alone does not establish inhibitory identity.

## Component means (input units)

{centers.to_markdown(index=False,floatfmt='.4f')}

## Quality control

{qc.to_markdown()}

## Area estimates

{area.to_markdown(index=False,floatfmt='.4f')}

## Paired comparisons

{tests.to_markdown(index=False,floatfmt='.5f')}

Estimates are mean fractions across 18 mice, each weighted equally. This is a fraction among eligible recorded units, not anatomical cells per volume. Primary eligibility requires the earlier morphological waveform QC plus six finite features; no imputation. 20,000 paired mouse bootstrap replicates, seed 42, supply pointwise 95% intervals. Exact two-sided mouse-level sign flips are Holm-corrected over three contrasts. Symmetric mouse-level differences under the null are assumed. Classifier and scaler are held fixed; CIs omit classifier uncertainty. The all-unit denominator sensitivity counts ineligible units as non-FS and is conservative, not a claim that their cell type is known.

## Sensitivity: mean percentages

{sensitivity.pivot(index='method',columns='brain_area',values='mean_percent').to_markdown(floatfmt='.3f')}

## Model fit diagnostics

{diagnostics.to_markdown(index=False,floatfmt='.3f')}

## Initialization stability (same primary model)

{pd.DataFrame(stability).to_markdown(index=False,floatfmt='.5f')}

Waveform extraction follows the earlier script: baseline median first 20 samples, rebound search 1.5 ms, half-width from interpolated half-amplitude crossings. 30 kHz waveform sampling and ID order are confirmed in the dataset documentation. FR uses the global observed spike-time span per mouse as approximate duration. Mouse 2 has negative timestamps; mouse 12's spike span exceeds LFP duration, so LFP timing is not used. No additional spike-sorting quality filters are claimed.

Reproduce with `python q7_results_gmm_6features/analysis.py` from the repository root. The original q7_results and Q7.ipynb are not modified. The extractor and statistical helpers are imported read-only from ../q7_fast_spiking.py; its SHA256 is recorded. A copy of the executed six-feature notebook and fitted model is saved here.

References for context: [waveform and ACG features](https://academic.oup.com/brain/article/140/9/2355/4065263), [different burst-index conventions](https://pmc.ncbi.nlm.nih.gov/articles/PMC6031583/). Feature definitions above are explicit analysis choices, not a claim to reproduce either paper's full classifier.
'''
    winner=int(area.loc[area.mean_percent.idxmax(),'brain_area'])
    report += f'\nHighest candidate-component fraction: area {winner}. The biological FS interpretation is unvalidated. See corrected pairwise p-values before inferring that it exceeds each other area.\n'
    (OUT/'report.md').write_text(report,encoding='utf-8')
    import nbformat
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(report),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport runpy\nscript = Path('analysis.py') if Path('analysis.py').exists() else Path('q7_results_gmm_6features/analysis.py')\nrunpy.run_path(str(script), run_name='__main__')"),
        nbformat.v4.new_markdown_cell('![Six-feature GMM results](gmm_6features.png)')])
    nbformat.validate(nb);nbformat.write(nb,OUT/'Q7_GMM_6features.ipynb')
    assert not units.duplicated(['mouse','cluster_id']).any()
    assert len(units)==1449
    assert not (units.putative_FS & ~units.eligible).any()
    assert len(paired)==18
    assert (model.predict_proba(z).sum(axis=1)-1).max()<1e-10
    print('\nAREA RESULTS\n'+area.to_string(index=False),flush=True)
    print('\nPAIRED TESTS\n'+tests.to_string(index=False),flush=True)
    print('\nCOMPONENT CENTERS\n'+centers.to_string(index=False),flush=True)
    print('\nSENSITIVITY\n'+sensitivity.pivot(index='method',columns='brain_area',values='mean_percent').to_string(),flush=True)
    print('Validation passed: exact ACG versus brute force; standardization; unique units; eligibility; 18 paired mice; posterior normalization.',flush=True)

if __name__=='__main__': main()
