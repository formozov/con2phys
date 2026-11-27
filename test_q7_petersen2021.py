"""Scientific checks for Q7: pair counting, elapsed waveform widths and fitting."""
import unittest
import tempfile
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
import q7_petersen2021 as q


class PetersenChecks(unittest.TestCase):
    def test_all_pairs_match_brute_force_including_nonadjacent_and_coincident(self):
        train = np.array([0.,0.,.00013,.0013,.0037,.0099,.0321,.0511,.0802])
        counts,rate = q.autocorrelogram(train)
        differences = train[None,:]-train[:,None]
        d = differences[~np.eye(len(train),dtype=bool)]
        d = d[abs(d)<.05025]
        b = (np.sign(d)*np.floor(abs(d)/.0005+.5)).astype(int)+100
        expected = np.bincount(b,minlength=201)
        np.testing.assert_array_equal(counts,expected)
        np.testing.assert_array_equal(counts,counts[::-1])
        np.testing.assert_allclose(rate,expected/(len(train)*.0005))
        self.assertEqual(q.autocorrelogram([0.,.001,.002])[0].sum(),6)

    def test_empty_and_flat_acgs_do_not_make_wide_labels(self):
        counts,rate = q.autocorrelogram([])
        self.assertEqual(counts.sum(),0)
        fit,_ = q.fit_acg(rate)
        self.assertFalse(fit['fit_success'])
        self.assertEqual(q.classify(.6,fit['tau_rise_ms'],True,fit['fit_success']),q.UNKNOWN)
        self.assertEqual(q.classify(.3,np.nan,True,False),q.NARROW)
        with self.assertRaises(ValueError):
            q.autocorrelogram([1.,0.])

    def test_waveform_elapsed_time_and_polarity(self):
        t = np.arange(128)/30
        wave = -np.exp(-.5*((t-1.4)/.055)**2)+.5*np.exp(-.5*((t-1.75)/.065)**2)
        metrics,aligned = q.waveform_metrics(wave)
        flipped,other = q.waveform_metrics(-wave)
        self.assertTrue(metrics['waveform_valid'])
        self.assertAlmostEqual(metrics['ttp_ms'],.35,delta=.009)
        self.assertEqual(metrics['ttp_ms'],flipped['ttp_ms'])
        np.testing.assert_allclose(aligned,other,equal_nan=True)
        self.assertTrue(flipped['polarity_flipped'])
        self.assertFalse(q.waveform_metrics(np.zeros(128))[0]['waveform_valid'])

    def test_classification_boundary_and_missingness(self):
        self.assertEqual(q.classify(.450,100.),q.NARROW)
        self.assertEqual(q.classify(.4500000000000002,100.),q.NARROW)
        self.assertEqual(q.classify(.451,6.),q.PYRAMIDAL)
        self.assertEqual(q.classify(.451,6.001),q.WIDE)
        self.assertEqual(q.classify(.451,np.nan),q.UNKNOWN)
        self.assertEqual(q.classify(.3,2.,False),q.UNKNOWN)
        self.assertEqual(q.classify(.44,2.,threshold=.425),q.PYRAMIDAL)

    def test_model_jacobian_and_noiseless_rise_time_recovery(self):
        x = np.arange(.5,50.1,.5)
        p = np.array([30.,8.,40.,.6,2.,.1,1.2,3.])
        np.testing.assert_allclose(q.acg_model(x,p,True),
            approx_derivative(lambda v:q.acg_model(x,v),p),rtol=1e-4,atol=1e-5)
        # The first bin is suppressed in the reference fit, so synthesize a curve
        # whose first bin is already clipped at zero. Recover prediction and tau.
        p = np.array([30.,9.,30.,1.8,1.,1.,1.2,1.])
        y = q.acg_model(x,p)
        self.assertEqual(y[0],0)
        rate = np.r_[y[::-1],0,y]
        fit,pred = q.fit_acg(rate)
        self.assertTrue(fit['fit_success'])
        self.assertGreater(fit['fit_r2'],.999)
        self.assertAlmostEqual(fit['tau_rise_ms'],9.,delta=.2)
        np.testing.assert_allclose(pred,y,atol=.01)

    def test_exact_permutation_null_and_consistent_effect(self):
        self.assertEqual(q.exact_signflip(np.zeros(6)),1)
        self.assertEqual(q.exact_signflip(np.ones(6)),2/64)

    def test_failed_broad_fit_stays_in_narrow_fraction_denominator(self):
        rows = []
        for mouse in [1,2]:
            for area in [1,2,3]:
                for cid,label in enumerate([q.NARROW,q.PYRAMIDAL,q.UNKNOWN]):
                    rows.append(dict(mouse=mouse,brain_area=area,cluster_id=cid,
                        cell_type=label,alternative_cell_type=label,classified=label!=q.UNKNOWN,
                        is_interneuron=label==q.NARROW,is_narrow_interneuron=label==q.NARROW,
                        waveform_valid=True,polarity_flipped=False,fit_success=label!=q.UNKNOWN,
                        fit_warning=label==q.UNKNOWN,initialization_label_disagreement=False,
                        ttp_ms=.3 if label==q.NARROW else .6,halfwidth_ms=.2,
                        tau_rise_ms=np.nan if label==q.UNKNOWN else 2.,fit_r2=.9,
                        firing_rate_Hz=5.,comparison_group='Interneurons' if label==q.NARROW
                        else ('Others (putative pyramidal)' if label==q.PYRAMIDAL else q.UNKNOWN)))
        with tempfile.TemporaryDirectory() as folder:
            tables = q.summarize(pd.DataFrame(rows),folder,q.Settings(bootstrap_repeats=100))
        np.testing.assert_allclose(tables['areas']['narrow_interneurons'][0].mean_percent,100/3)
        np.testing.assert_allclose(tables['areas']['all_interneurons'][0].mean_percent,50)


if __name__ == '__main__':
    unittest.main()
