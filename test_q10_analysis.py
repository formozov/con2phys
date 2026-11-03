"""Numerical checks for the scientific estimators, using independent examples."""
import unittest
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import q10_analysis as q


class TimescaleChecks(unittest.TestCase):
    def test_correlations_match_direct_pairwise_pearson(self):
        x = np.random.default_rng(3).poisson(2, size=(90, 10, 4)).astype(float)
        curves, counts = q.lag_autocorrelation(x, 8)
        for unit in range(4):
            for lag in range(1, 9):
                expected = np.mean([pearsonr(x[:, i, unit], x[:, i+lag, unit]).statistic
                                    for i in range(10-lag)])
                self.assertAlmostEqual(curves[unit, lag-1], expected, places=12)
                self.assertEqual(counts[unit, lag-1], 10-lag)

    def test_known_decay_and_nondecaying_controls(self):
        lag = np.arange(50, 401, 50)
        fit = q.fit_decay(lag, .2*np.exp(-lag/125.)+.04)
        self.assertTrue(fit['accepted'])
        self.assertAlmostEqual(fit['tau_ms'], 125., places=3)
        self.assertFalse(q.fit_decay(lag, np.ones(8)*.1)['accepted'])
        self.assertFalse(q.fit_decay(lag, np.arange(8)*.02)['accepted'])

    def test_ar1_recovery_without_cross_trial_pairs(self):
        rng = np.random.default_rng(4)
        alpha = np.exp(-.05/.12)
        x = rng.normal(size=(12000, 10, 1))
        for i in range(1, 10):
            x[:, i] = alpha*x[:, i-1]+np.sqrt(1-alpha**2)*x[:, i]
        acf, _ = q.lag_autocorrelation(x, 8)
        fit = q.fit_decay(np.arange(50, 401, 50), acf[0])
        self.assertTrue(fit['accepted'])
        self.assertLess(abs(fit['tau_ms']-120), 15)

    def test_trial_exclusions_and_half_open_bins(self):
        trials = pd.DataFrame(dict(trial_start=[0, 2, 4, 6], stim_start=[1, 2.3, 5, 5],
                                   outcome=[1.2, 2.5, 5.2, 6.2], trial_end=[1.5, 3, 5.5, 6.5]))
        starts, qc = q.baseline_trials(trials, 0, 10, .5)
        np.testing.assert_array_equal(starts, [.5, 4.5])
        self.assertEqual(list(qc.status), ['ok', 'short_foreperiod', 'ok', 'invalid_event_order'])
        b = q.bin_trials([np.array([.5, .75, 1.])], np.array([.5]), .5, .25)
        np.testing.assert_array_equal(b[:, :, 0], [[1, 1]])

    def test_pca_variance_uses_training_trials_only(self):
        x = np.random.default_rng(8).poisson(3, size=(100, 10, 6)).astype(float)
        train, test = np.arange(50), np.arange(50, 100)
        a = q.pca_curves(x, train, test, 8)
        x[test] *= 5
        b = q.pca_curves(x, train, test, 8)
        np.testing.assert_allclose(a['explained'], b['explained'], atol=1e-14)
        self.assertEqual(a['acf'].shape, (3, 8))

    def test_bootstrap_refits_pooled_curves_and_preserves_pairs(self):
        rows = []
        lag = np.arange(50, 401, 50)
        for mouse in range(1, 5):
            for area in (1, 2, 3):
                y = (.1+mouse*.01)*np.exp(-lag/100.) + .01*area
                rows.extend(dict(mouse=mouse, brain_area=area, lag_ms=t, acf=v, weight=mouse)
                            for t, v in zip(lag, y))
        summary, pairs, _ = q.bootstrap_group(pd.DataFrame(rows), 50, n_boot=30)
        for fit in summary:
            self.assertAlmostEqual(fit['tau_ms'], 100., places=3)
            self.assertEqual(fit['bootstrap_valid_fraction'], 1)
        for pair in pairs:
            self.assertAlmostEqual(pair['ci_low_ms'], 0., places=6)
            self.assertAlmostEqual(pair['ci_high_ms'], 0., places=6)


if __name__ == '__main__':
    unittest.main()
