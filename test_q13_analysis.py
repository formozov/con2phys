"""Scientific invariants for Q13 (synthetic data, no raw recordings needed)."""
import unittest
import numpy as np
import pandas as pd
from q13_analysis import bin_activity, covariance, participation_ratio, timing_qc, signflip, holm


class TestQ13(unittest.TestCase):
    def test_known_dimensions_and_scale(self):
        self.assertAlmostEqual(participation_ratio(np.eye(5)), 5)
        self.assertAlmostEqual(participation_ratio(np.ones((5, 5))), 1)
        self.assertAlmostEqual(participation_ratio(np.diag([3., 1.])), 1.6)
        self.assertAlmostEqual(participation_ratio(27*np.diag([3., 1.])), 1.6)
        self.assertTrue(np.isnan(participation_ratio(np.zeros((5, 5)))))

    def test_half_open_bins_and_no_outside_spikes(self):
        spikes = [np.array([-.1, 0, .1, .2, .29, .3, .9, 1., 1.1, 1.2])]
        x, ti, tails = bin_activity(spikes, [[0, .3], [1, 1.25]], .1)
        np.testing.assert_array_equal(x.ravel(), [1, 1, 2, 1, 1])
        np.testing.assert_array_equal(ti, [0, 0, 0, 1, 1])
        np.testing.assert_allclose(tails, [0, .05], atol=1e-12)

    def test_trial_weighting_invariant_to_duplicated_long_trial_bins(self):
        x = np.array([[1., 0], [0, 1], [4, 2], [2, 4]])
        c = covariance(x, [0, 0, 1, 1])
        longer = np.concatenate([x[:2], np.repeat(x[2:], 20, axis=0)])
        np.testing.assert_allclose(c, covariance(longer, [0, 0]+[1]*40))
        self.assertFalse(np.allclose(c, covariance(longer)))

    def test_eigenspectrum_agrees_with_pr(self):
        rng = np.random.default_rng(13)
        c = covariance(rng.normal(size=(500, 7)) @ np.diag(np.arange(1, 8)))
        eig = np.linalg.eigvalsh(c)
        self.assertAlmostEqual(participation_ratio(c), eig.sum()**2/(eig@eig))

    def test_timing_rules_independent_of_labels(self):
        t = pd.DataFrame(dict(trial_start=[0., 3., 7., 12.], stim_start=[1., 4., 8., 13.],
            outcome=[2., 6., 10., 14.], trial_end=[2.5, 8., 11., 15.], variable_C=[1, 99, 2, 0]))
        q = timing_qc(t, -1, 16)
        self.assertTrue(q.primary_keep.iloc[0])  # C=1 is never excluded by its label.
        self.assertEqual(q.status.iloc[1], 'overlaps_next_trial')
        t.variable_C = 999
        pd.testing.assert_series_equal(q.primary_keep, timing_qc(t, -1, 16).primary_keep)

    def test_exact_inference(self):
        self.assertAlmostEqual(signflip(np.ones(4)), .125)
        self.assertEqual(signflip(np.zeros(4)), 1.)
        np.testing.assert_allclose(holm([.01, .03, .2]), [.03, .06, .2])


if __name__ == '__main__':
    unittest.main()
