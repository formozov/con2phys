"""Scientific and pipeline checks for the all-animal Q6 extension."""
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np
import pandas as pd
from scipy.signal import detrend
from statsmodels.tsa.api import VAR
from threadpoolctl import threadpool_limits

from directional_connectivity import (fit_directional_epoch, median_lfp_channels,
    calculate_directional_connectivity, summarize_directional_edges)
from q6_analysis import (Settings, DIRECTIONS, add_cohort_flags, group_analysis,
    inspect_inputs, signflip, holm, run_all, write_report)


class DirectionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limiter = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limiter.restore_original_limits()

    def test_fast_wald_matches_statsmodels_and_nested_ols(self):
        rng = np.random.default_rng(16)
        for k,p in ((3,2),(6,3)):
            x = rng.normal(size=(900,k))
            x[1:,1] += .5*x[:-1,0]
            names = [f'x{i}' for i in range(k)]
            rows = fit_directional_epoch(x,names,p)
            z = detrend(x,axis=0,type='linear')
            z /= z.std(axis=0)
            model = VAR(pd.DataFrame(z,columns=names)).fit(p,trend='c')
            design = np.column_stack([np.ones(len(z)-p)] + [z[p-len_:len(z)-len_] for len_ in range(1,p+1)])
            full_sse = np.sum(np.asarray(model.resid)**2,axis=0)
            for row in rows:
                a,b = names.index(row['source_signal']),names.index(row['target_signal'])
                test = model.test_causality(names[b],[names[a]],kind='f')
                self.assertAlmostEqual(row['F'],test.test_statistic,places=9)
                self.assertAlmostEqual(row['p_nominal'],test.pvalue,places=9)
                keep = np.ones(design.shape[1],bool)
                keep[1+a+np.arange(p)*k] = False
                residual = z[p:] - design[:,keep] @ np.linalg.lstsq(design[:,keep],z[p:],rcond=None)[0]
                reference = np.log(np.sum(residual[:,b]**2)/full_sse[b])
                self.assertAlmostEqual(row['GC'],reference,places=10)

    def test_known_direction_and_scale_invariance(self):
        rng = np.random.default_rng(60)
        x = np.zeros((4000,3))
        noise = rng.normal(size=x.shape)
        for t in range(1,len(x)):
            x[t,0] = .5*x[t-1,0] + noise[t,0]
            x[t,1] = .4*x[t-1,1] + .9*x[t-1,0] + noise[t,1]
            x[t,2] = .3*x[t-1,2] + noise[t,2]
        names = ['a','b','c']
        r = fit_directional_epoch(x,names,1)
        values = {(a['source_signal'],a['target_signal']):a['GC'] for a in r}
        self.assertGreater(values[('a','b')],10*values[('b','a')])
        scaled = fit_directional_epoch(x * [1e-4,10,2],names,1)
        np.testing.assert_allclose([a['GC'] for a in r],[a['GC'] for a in scaled],rtol=1e-8,atol=1e-12)

    def test_chunked_median_and_validation(self):
        x = np.random.default_rng(1).normal(size=(8,101))
        np.testing.assert_array_equal(median_lfp_channels(x,13),np.median(x,axis=0))
        with self.assertRaises(ValueError):
            fit_directional_epoch(np.ones((500,3)),['a','b','c'],2)

    @staticmethod
    def make_recording(folder,seed=1,negative_spike=False):
        folder.mkdir(parents=True,exist_ok=True)
        rng = np.random.default_rng(seed)
        for area in (1,2,3):
            np.save(folder/f'lfp_{area}.npy',rng.normal(size=(2,600)))
        times = np.tile(np.arange(.01,5.9,.05),3)
        if negative_spike:
            times[0] = -.1
        np.save(folder/'spikes.npy',times)
        np.save(folder/'clusters.npy',np.repeat([1,2,3],len(times)//3))
        np.save(folder/'brain_area.npy',dict(cluster_id=np.array([1,2,3]),brain_area=np.array([1,2,3])))

    def test_bad_spike_alignment_does_not_discard_lfp(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            self.make_recording(root/'1',negative_spike=True)
            result = calculate_directional_connectivity(root,fs=100,bin_seconds=.01,
                lag_bins=2,epoch_seconds=2,workers=2)
            self.assertEqual(set(result['edges'].modality),{'LFP-LFP'})
            self.assertEqual(len(result['edges']),18)
            failed = result['qc'].loc[result['qc'].status.eq('excluded')]
            self.assertEqual(set(failed.modality),{'spike-spike','spike-LFP'})

    def test_duplicates_and_bh_eligibility(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            self.make_recording(root/'1')
            self.make_recording(root/'2')
            _, records = inspect_inputs([root/'1',root/'2'])
            self.assertFalse(records.lfp_primary.any())
            self.assertEqual(records.lfp_representative.tolist(),[True,False])
            raw = pd.DataFrame([dict(num_rec=1,modality=m,source_signal=a,target_signal=b,
                source_region=1,target_region=2,epoch=0,GC=.1,p_nominal=.001,inference_qualified=True)
                for m,a,b in [('LFP-LFP','LFP1','LFP2'),('spike-spike','spikes1','spikes2')]])
            marked = add_cohort_flags(raw,records)
            edges, _ = summarize_directional_edges(marked)
            self.assertTrue(edges.loc[edges.modality.eq('LFP-LFP'),'q_BH'].isna().all())
            self.assertTrue(edges.loc[edges.modality.eq('spike-spike'),'q_BH'].notna().all())

    def test_mouse_level_inference_and_diagnostic_gate(self):
        edges, qc = [], []
        for rec in range(1,13):
            for epoch in range(10):
                qc.append(dict(num_rec=rec,epoch=epoch,modality='LFP-LFP'))
                for j,direction in enumerate(DIRECTIONS):
                    a,b = map(int,direction.split('->'))
                    edges.append(dict(num_rec=rec,epoch=epoch,scope='LFP->LFP',direction=direction,
                        source_region=a,target_region=b,modality='LFP-LFP',GC=.1 if j == 0 else .001*(j+1),
                        inference_qualified=True,cohort_eligible=True,representative_eligible=True))
        s = replace(Settings(),bootstrap_repeats=100)
        result = group_analysis(pd.DataFrame(edges),pd.DataFrame(qc),pd.DataFrame(),s)
        options = result['direction_summary'].query("cohort == 'primary' and variant == 'qualified_only' and family == 'questionnaire_options'")
        self.assertTrue(options.n_mice.eq(12).all())
        self.assertEqual(options.loc[options['mean'].idxmax(),'direction'],'1->2')
        tests = result['paired_comparisons'].query("cohort == 'primary' and variant == 'qualified_only' and family == 'questionnaire_options'")
        self.assertTrue(tests.p_holm.lt(.05).all())
        low = pd.DataFrame(edges)
        low['inference_qualified'] = low.epoch < 4
        gated = group_analysis(low,pd.DataFrame(qc),pd.DataFrame(),s)
        self.assertFalse(gated['direction_summary'].variant.eq('qualified_only').any())
        self.assertTrue(gated['paired_comparisons'].p.isna().all())
        self.assertEqual(signflip(np.ones(8)),2/256)
        np.testing.assert_allclose(holm([.01,.03,.04]),[.03,.06,.06])

    def test_end_to_end_report_and_completed_cache(self):
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = Path(tmp)
            self.make_recording(root/'data'/'1',seed=1)
            self.make_recording(root/'data'/'2',seed=2,negative_spike=True)
            s = replace(Settings(),fs=100,lag_bins=2,epoch_seconds=2,bootstrap_repeats=50,
                        min_qualified_epochs=1,min_qualified_fraction=.1,min_mice=2,workers=2)
            first = run_all(root/'data',root/'out',s)
            report = write_report(first,root/'out',s)
            self.assertIn('Attempted 2 recordings',report)
            second = run_all(root/'data',root/'out',s)
            pd.testing.assert_frame_equal(first['direction_summary'],second['direction_summary'],check_dtype=False,
                                          rtol=1e-10,atol=1e-12)
            self.assertTrue((root/'out'/'checkpoints'/'2'/'complete.json').exists())


if __name__ == '__main__':
    unittest.main()
