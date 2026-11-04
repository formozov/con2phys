"""Larger-population analyses for Q13; all outputs remain local.

The moment model is a finite-population standardization, not a noise-debiased
latent-dimension estimator. Its numerator and denominator are exact subset
expectations; their ratio is generally different from mean subset PR.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REFERENCES = (5, 10, 20, 30)
SPLITS = 100


def covariance_moments(cov):
    """Estimate all-neuron diagonal/pair moments, including both pair orders."""
    c = np.asarray(cov, float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or len(c) < 2:
        raise ValueError('Need a square covariance matrix with at least 2 neurons.')
    diagonal = np.diag(c)
    m = len(c)
    diag_square = np.mean(diagonal**2)
    pair_diag = (diagonal.sum()**2 - diagonal@diagonal) / (m*(m-1))
    off_square = (np.sum(c*c) - diagonal@diagonal) / (m*(m-1))
    return dict(n_recorded=m, mean_variance=float(diagonal.mean()),
        diag_square=float(diag_square), pair_diag=float(max(0., pair_diag)),
        off_square=float(max(0., off_square)))


def predict_pr(moments, n):
    """Ratio E[(tr C_S)^2]/E[tr(C_S^2)] for a uniform N-neuron subset.

    Exact ratio of moments when N <= M; extends the same pair moments when
    N > M, which requires a representative-neuron/stationarity assumption.
    At N=M this equals full-recording PR by algebra, not validation.
    """
    n = np.asarray(n, float)
    if np.any(n < 1):
        raise ValueError('Population sizes must be positive.')
    numerator = moments['diag_square'] + (n-1)*moments['pair_diag']
    denominator = moments['diag_square'] + (n-1)*moments['off_square']
    return np.divide(numerator, denominator, out=np.full_like(n, np.nan), where=denominator>0)


def pr(cov):
    denominator = np.sum(cov*cov)
    return float(np.trace(cov)**2 / denominator) if denominator > 0 else np.nan


def analyze_population(cov, cluster_ids, mouse, area, bin_ms, seed=13, repeats=100):
    """Curves, reference estimates and disjoint-neuron calibration diagnostics."""
    m = len(cov)
    moments = covariance_moments(cov)
    shared = dict(mouse=mouse, area=area, bin_ms=bin_ms, n_recorded=m)
    curve, model_curve, references, checks = [], [], [], []
    for n in range(3, m+1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, mouse, area, n]))
        subsets = [np.arange(m)] if n == m else [rng.choice(m, n, replace=False) for _ in range(repeats)]
        values = np.array([pr(cov[np.ix_(ix, ix)]) for ix in subsets])
        finite = values[np.isfinite(values)]
        curve.append(dict(**shared, n_neurons=n, mean=float(finite.mean()) if len(finite) else np.nan,
            subset_sd=float(finite.std(ddof=1)) if len(finite)>1 else 0.,
            subset_q025=float(np.quantile(finite,.025)) if len(finite) else np.nan,
            subset_q975=float(np.quantile(finite,.975)) if len(finite) else np.nan,
            n_subsets=len(values), undefined_subsets=int((~np.isfinite(values)).sum()),
            unique_units_used=len(np.unique(np.concatenate(subsets))),
            model_pr=float(predict_pr(moments,n))))
    for n in range(3, max(m, max(REFERENCES))+1):
        model_curve.append(dict(**shared, n_neurons=n, predicted_pr=float(predict_pr(moments,n)),
                                extrapolated=n>m))
    for n in REFERENCES:
        value = float(predict_pr(moments,n))
        references.append(dict(**shared, reference_n=n, pr=value, extrapolated=n>m,
            extrapolation_factor=n/m, within_pr_bounds=bool(1-1e-9<=value<=n+1e-9)))
    # Calibrate on one random half and assess a disjoint other half. Temporal
    # samples are shared, so this checks neuron representativeness, not time CV.
    rng = np.random.default_rng(np.random.SeedSequence([seed,mouse,area,902]))
    for repeat in range(SPLITS):
        permutation = rng.permutation(m)
        calibration, heldout = permutation[:m//2], permutation[m//2:]
        calibrated = covariance_moments(cov[np.ix_(calibration,calibration)])
        predicted = float(predict_pr(calibrated,len(heldout)))
        observed = pr(cov[np.ix_(heldout,heldout)])
        checks.append(dict(**shared, repeat=repeat, n_calibration=len(calibration), n_heldout=len(heldout),
            predicted_pr=predicted, observed_pr=observed, error=predicted-observed,
            absolute_relative_error=abs(predicted-observed)/observed if observed>0 else np.nan,
            calibration_ids=';'.join(str(int(x)) for x in np.asarray(cluster_ids)[calibration]),
            heldout_ids=';'.join(str(int(x)) for x in np.asarray(cluster_ids)[heldout])))
    return curve, model_curve, references, checks, dict(**shared, **{k:v for k,v in moments.items() if k!='n_recorded'},
        full_pr=pr(cov), identity_error=float(predict_pr(moments,m))-pr(cov))


def summarize_curves(curves, seed=13):
    """Pointwise CIs with an explicitly matched mouse cohort at each N.

    'all_18' keeps a fixed cohort and therefore ends at N=5. 'eligible' admits
    a mouse only if all 3 areas support N. Larger populations are also displayed
    individually, so all recorded neurons appear in the full curves.
    """
    rows = []
    for (width,n), g in curves.groupby(['bin_ms','n_neurons']):
        wide = g.pivot(index='mouse',columns='area',values='mean').reindex(columns=[1,2,3]).dropna()
        for cohort in ['eligible','all_18']:
            if len(wide)<2 or (cohort=='all_18' and len(wide)!=18):
                continue
            v = wide.to_numpy()
            rng = np.random.default_rng(seed)
            boot = v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1)
            for i,a in enumerate([1,2,3]):
                rows.append(dict(bin_ms=width,n_neurons=n,area=a,cohort=cohort,n_mice=len(v),
                    mean=v[:,i].mean(),ci_low=np.quantile(boot[:,i],.025),ci_high=np.quantile(boot[:,i],.975),
                    mouse_ids=';'.join(str(int(x)) for x in wide.index)))
    return pd.DataFrame(rows)


def finish_population(records, out, summary, per_mouse, seed=13):
    """Export analysis, paired mouse statistics, plots and report section."""
    from q13_analysis import summarize
    curves, model_curves, references, checks, moments = [pd.DataFrame(v) for v in records]
    model_scores = references.assign(variant='all_neuron_moment_model',segment='full',
        n_setting=references.reference_n.astype(str),n_neurons=references.reference_n,
        repeat=0,n_bins=0,n_trials=0)
    # n_bins/n_trials are not estimand metadata here; real values are retained in
    # bin_qc.csv. The exported model_per_mouse table comes from references.
    _, model_summary, model_tests = summarize(model_scores)
    model_summary['reference_n'] = model_summary.n_setting.astype(int)
    model_tests['reference_n'] = model_tests.n_setting.astype(int)
    extras = references.groupby(['bin_ms','reference_n','area'],as_index=False).extrapolated.sum().rename(
        columns={'extrapolated':'n_extrapolated'})
    model_summary = model_summary.merge(extras,on=['bin_ms','reference_n','area'])
    checks_summary = checks.groupby(['bin_ms','mouse','area'],as_index=False).agg(
        median_absolute_relative_error=('absolute_relative_error','median'),
        q90_absolute_relative_error=('absolute_relative_error',lambda v:v.quantile(.9)),
        mean_error=('error','mean'),n_splits=('repeat','size'))
    frames = dict(population_curves=curves,population_curve_summary=summarize_curves(curves,seed),
        model_curves=model_curves,model_per_mouse=references,model_area_summary=model_summary,
        model_paired_comparisons=model_tests,model_validation=checks,
        model_validation_summary=checks_summary,model_moments=moments)
    for name,frame in frames.items():
        frame.to_csv(Path(out)/(name+'.csv'),index=False)
    make_population_plot(frames, per_mouse, summary, out)
    write_population_report(frames, per_mouse, summary, out)
    return frames


def make_population_plot(frames, per_mouse, summary, out):
    fig, axes = plt.subplots(1,3,figsize=(15,4.6),constrained_layout=True)
    colors = ['#246bce','#db8131','#8b60be']
    matched = per_mouse.query("variant=='counts_trial_weighted' and segment=='full' and bin_ms==20 and n_setting=='within_mouse_min'")
    for _,r in matched.pivot(index='mouse',columns='area',values='pr').iterrows():
        axes[0].plot([1,2,3],r,'o-',color='#b6c1cf',lw=.8,ms=3,alpha=.6)
    g=summary.query("variant=='counts_trial_weighted' and segment=='full' and bin_ms==20 and n_setting=='within_mouse_min'").sort_values('area')
    axes[0].errorbar(g.area,g['mean'],yerr=[g['mean']-g.ci_low,g.ci_high-g['mean']],fmt='o',color='#142f54',capsize=5)
    axes[0].set(title='Match within each mouse',xlabel='Brain area',ylabel='Participation ratio',xticks=[1,2,3])
    for a,color in zip([1,2,3],colors):
        for mouse, g in frames['population_curves'].query('bin_ms==20 and area==@a').groupby('mouse'):
            axes[1].plot(g.n_neurons,g['mean'],color=color,alpha=.24,lw=.8)
        g=frames['model_area_summary'].query('bin_ms==20 and area==@a').sort_values('reference_n')
        axes[2].errorbar(g.reference_n,g['mean'],yerr=[g['mean']-g.ci_low,g.ci_high-g['mean']],
            fmt='o-',color=color,label=f'Area {a}',capsize=3)
    axes[1].set(title='Every mouse-area, up to all neurons',xlabel='Neurons N',ylabel='Mean subset PR')
    axes[2].set(title='All-neuron model; all 18 mice',xlabel='Reference population N',ylabel='Moment-standardized PR')
    axes[2].legend()
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(Path(out)/'population_extension.png',dpi=170)
    plt.close(fig)


def write_population_report(frames, per_mouse, summary, out):
    matched = summary.query("variant=='counts_trial_weighted' and segment=='full' and bin_ms==20 and n_setting=='within_mouse_min'")
    counts = per_mouse.query("variant=='counts_trial_weighted' and segment=='full' and bin_ms==20 and n_setting=='within_mouse_min'").groupby('mouse').n_neurons.first()
    lines=['## Using larger recorded populations', '',
        'The five-neuron comparison remains the original primary analysis. The following requested extensions are exploratory and keep the same trial QC and equal-trial weighting. All four physical bin widths (10, 20, 50, 100 ms) are analyzed.', '',
        '### 1. Match counts separately within each mouse', '',
        f'For each mouse use N_mouse = min(N_area1, N_area2, N_area3), ranging from {counts.min()} to {counts.max()} neurons. All 18 mice remain paired, but the target population size varies across mice. Each area contributes 100 random subsets; areas at their full size have identical subsets. This estimates an average over the observed mouse-specific population sizes, not PR at one common N.', '',
        '| Area | Mean PR at mouse-specific N | 95% mouse CI |', '|---|---:|---:|']
    for r in matched.itertuples():
        lines.append(f'| {r.area} | {r.mean:.3f} | {r.ci_low:.3f} to {r.ci_high:.3f} |')
    lines+=['', 'The original paired_comparisons.csv contains the within-mouse-min contrasts (n_setting=within_mouse_min), with Holm correction within each bin-width family.', '',
        '### 2. Individual dimensionality curves PR(N)', '',
        'Every integer N from 3 to the full recorded area count is evaluated in each mouse-area, using 100 random subsets unless N equals the full count (one unique population). The same subset seed is reused across bin widths and agrees with the existing fixed-N analysis. Every recorded neuron enters its full-population endpoint. No neurons from different mice are concatenated.', '',
        'population_curves.csv gives means, subset spread (SD and 2.5–97.5% quantiles), undefined-subset counts and unique neuron coverage. Subset quantiles describe variability between neuron samples and are not confidence intervals across mice. Individual curves are the main display. For pooled curves, each N uses only mice that support N in all three areas; cohort IDs and counts are exported. The separate fixed-all-18 cohort ends at N=5. Changing-cohort curves must not be interpreted as pure within-population scaling.', '',
        '### 3. All-neuron covariance-moment standardization', '',
        'All recorded neurons in a mouse-area contribute to three moments of the weighted covariance matrix: A = mean_i C_ii^2; B = mean_(i!=j) C_ii C_jj; G = mean_(i!=j) C_ij^2. Ordered off-diagonal pairs are used. The finite-population moment prediction is:', '',
        '**D_moment(N) = [A + (N−1) B] / [A + (N−1) G].**', '',
        'For uniform subsets of N neurons from the recorded M neurons, E[(tr C_subset)^2] = N A + N(N−1) B and E[tr(C_subset^2)] = N A + N(N−1) G. Thus the prediction is the exact ratio of these expectations for N<=M, rather than E[PR_subset]. These two estimands differ, particularly for small N and heterogeneous variances. The model equals the directly observed PR at N=M by identity; that equality is not independent validation.', '',
        'When N exceeds the recorded M, retaining the same moments is an extrapolation that assumes representative recorded neurons and stable pair statistics. References N=5,10,20,30 are evaluated for all 18 mice; extrapolation flags and factors are exported. This does not estimate anatomical network size, correct spike noise, or debias finite temporal samples. The formula is a finite-population refinement derived here from covariance-moment identities; the general strategy is described in [Strong and localized recurrence controls the dimensionality of neural activity across brain areas](https://www.nature.com/articles/s41593-026-02395-w). It is not a direct implementation of that paper\'s temporal bias correction.', '',
        '| Reference N (20 ms) | Area 1 mean [95% CI] | Area 2 mean [95% CI] | Area 3 mean [95% CI] | Extrapolated mice, areas 1/2/3 |', '|---|---|---|---|---|']
    for n,g in frames['model_area_summary'].query('bin_ms==20').groupby('reference_n'):
        g=g.set_index('area').loc[[1,2,3]]
        lines.append(f'| {n} | '+' | '.join(f'{r["mean"]:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]' for _,r in g.iterrows())+' | '+' / '.join(str(int(v)) for v in g.n_extrapolated)+' |')
    checks=frames['model_validation_summary'].query('bin_ms==20')
    lines+=['', '#### Calibration on disjoint neuron subsets', '',
        'For 100 random neuron splits per mouse-area, estimate moments from one half and predict the observed PR of the disjoint other half. Export neuron IDs for both halves to verify disjointness. This tests transfer across neurons; both halves share time samples, so it is not held-out-trial validation or a test of extrapolation beyond the recorded population. It also reflects the ratio-of-moments versus mean-PR distinction. Small populations give noisy half-split calibrations.', '',
        f'At 20 ms, the median across mouse-areas of their median absolute relative prediction error is {checks.median_absolute_relative_error.median()*100:.1f}%; the largest mouse-area median is {checks.median_absolute_relative_error.max()*100:.1f}%. These diagnostics quantify model sensitivity and are not a universal accuracy guarantee.', '',
        'model_validation.csv contains all split predictions; model_validation_summary.csv reports each mouse-area\'s errors. Compare predicted curves to observed subsampling means over the supported range. Reference estimates are secondary; a large extrapolation factor or poor split prediction should reduce confidence in that mouse-area\'s standardized value.', '',
        'Group intervals and paired tests use 10,000 paired mouse resamples and exact sign flips, conditional on the observed covariance estimates. Model families are corrected across their three area contrasts separately at each reference N and bin width; there is no global multiplicity correction. These intervals do not incorporate full within-mouse trial or covariance-estimation uncertainty. No confidence claim is made for an unobserved whole brain area.', '',
        '![Larger-population comparisons](population_extension.png)', '']
    text='\n'.join(lines)
    (Path(out)/'population_report.md').write_text(text,encoding='utf-8')
    path=Path(out)/'report.md'
    report=path.read_text(encoding='utf-8')
    report=report.replace('## Task intervals and segment meaning',text+'\n## Task intervals and segment meaning',1)
    report=report.replace('No extrapolation to unrecorded neurons is made.',
        'The observed-subset analyses make no extrapolation. The secondary moment model explicitly labels reference sizes above recorded counts as extrapolations.')
    path.write_text(report,encoding='utf-8')
