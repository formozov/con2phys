"""Checks for trial boundaries, blocked evaluation, and temporal-selection leakage."""
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import q11_analysis as q


class DecodingChecks(unittest.TestCase):
    def test_half_open_bins_exclude_iti_and_trial_end(self):
        events = np.array([[1., 2., 3., 4.], [6., 7., 8., 9.]])
        train = np.array([0., 1., 1.5, 2., 3., 4., 4.5, 5., 6., 7., 8., 9., 10.])
        features = q.phase_features([train], events, 1)
        np.testing.assert_allclose(features[0][:, 0, 0]**2, [2., 1.])
        np.testing.assert_allclose(features[1][:, 0, 0]**2, [1., 1.])
        np.testing.assert_allclose(features[2][:, 0, 0]**2, [1., 1.])
        # Adding arbitrarily many ITI spikes must leave every feature unchanged.
        contaminated = np.sort(np.r_[train, np.repeat([.5, 4., 5.5, 9.5], 100)])
        for a, b in zip(features, q.phase_features([contaminated], events, 1)):
            np.testing.assert_array_equal(a, b)

    def test_qc_rejects_cross_trial_and_malformed_events(self):
        trials = pd.DataFrame(dict(trial_start=[0., 4., 8., 12., 16.],
            stim_start=[1., 5., 9., 13., 17.], outcome=[2., 6., 7., 14., np.nan],
            trial_end=[3., 8.5, 11., 15., 19.], variable_A=[0, 1, 0, 1, 0]))
        qc = q.trial_qc(trials, 0, 20)
        self.assertEqual(qc.status.tolist(), ["ok", "overlaps_next_trial", "invalid_event_order", "ok", "nonfinite_event"])

    def test_fixed_exposure_ignores_spikes_after_window(self):
        events = np.array([[1., 2., 3., 4.]])
        s = np.array([1., 1.025, 1.05, 2., 2.05, 3., 3.05])
        original = q.phase_features([s], events, 1, fixed_window=.05)
        augmented = np.sort(np.r_[s, np.repeat([1.1, 1.9, 2.1, 2.9, 3.1, 3.9], 100)])
        for a, b in zip(original, q.phase_features([augmented], events, 1, fixed_window=.05)):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose([f[0, 0, 0]**2*.05 for f in original], [2, 1, 1])
        with self.assertRaises(ValueError):
            q.phase_features([s], events, 1, fixed_window=1.1)

    def test_blocks_are_disjoint_cover_all_trials_and_purge_neighbors(self):
        rows = np.arange(103)*2
        coverage = np.zeros(len(rows), int)
        for train, test in q.blocked_splits(rows):
            coverage[test] += 1
            self.assertFalse(np.isin(train, test).any())
            self.assertTrue((np.abs(train[:, None]-test[None, :]) > 1).all())
        np.testing.assert_array_equal(coverage, 1)

    def test_temporal_signal_recovery_and_outer_label_isolation(self):
        rng = np.random.default_rng(81)
        y = np.tile([0, 1], 120)
        x = {"noise": rng.normal(size=(240, 3)),
             "signal": (2*y-1)[:, None]*3 + rng.normal(size=(240, 3))*.5}
        with threadpool_limits(limits=1):
            scores, probs, selection, _ = q.nested_decode(x, y, np.arange(240))
            self.assertGreater(scores["nested_selected"]["balanced_accuracy"], .98)
            self.assertTrue(all(s["selected"] == "signal" for s in selection))
            changed = y.copy()
            changed[:48] = 1-changed[:48]
            _, other_probs, other_selection, _ = q.nested_decode(x, changed, np.arange(240))
        # The first outer fold never accesses its test labels when choosing/fitting.
        self.assertEqual(selection[0], other_selection[0])
        np.testing.assert_array_equal(probs["nested_selected"][:48], other_probs["nested_selected"][:48])

    def test_balanced_metrics_handle_majority_prediction(self):
        y = np.r_[np.zeros(10, int), np.ones(90, int)]
        result = q.score(y, np.ones(100)*.5)
        self.assertEqual(result["balanced_accuracy"], .5)
        self.assertEqual(result["roc_auc"], .5)
        self.assertEqual(result["balanced_log_gain_bits"], 0.)


if __name__ == "__main__":
    unittest.main()
