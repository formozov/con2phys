"""Q12 checks: C-label handling, known segment recovery, leakage, and inference."""
import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import q12_analysis as q


class Q12Checks(unittest.TestCase):
    def test_qc_uses_C_not_A_and_preserves_rare_category(self):
        trials = pd.DataFrame(dict(trial_start=[0., 4., 8., 80.],
            stim_start=[1., 5., 9., 81.], outcome=[2., 6., 69., 82.],
            trial_end=[3., 7., 70., 83.], variable_C=[0, 2, 1, 9],
            variable_A=[np.nan]*4))
        qc = q.trial_qc(trials, 0, 90)
        self.assertEqual(qc.status.tolist(), ["ok", "ok", "phase_longer_than_cap", "invalid_C"])
        self.assertEqual(qc.variable_C.iloc[2], 1)
        trials.loc[2, ["outcome", "trial_end"]] = [10., 11.]
        self.assertEqual(q.trial_qc(trials, 0, 90).status.iloc[2], "outside_binary_C_target")

    def test_known_middle_segment_and_outer_test_label_isolation(self):
        rng = np.random.default_rng(120)
        y = np.tile([0, 1], 90)
        features = {name: rng.normal(size=(len(y), 3)) for name in q.PHASES}
        features[q.PHASES[1]] = (2*y-1)[:, None]*3 + rng.normal(size=(len(y), 3))*.3
        for method in ["logistic", "LDA"]:
            with self.subTest(method=method), threadpool_limits(limits=1):
                scores, pred, selection, folds = q.decode(features, y, np.arange(len(y)), method)
                self.assertGreater(scores["nested_selected"]["balanced_accuracy"], .98)
                self.assertTrue(all(s["segment"] == q.PHASES[1] for s in selection if s["selected"]))
                changed = y.copy()
                changed[folds == 0] = 1 - changed[folds == 0]
                _, altered, other_selection, _ = q.decode(features, changed, np.arange(len(y)), method)
                np.testing.assert_array_equal(pred["nested_selected"][folds == 0], altered["nested_selected"][folds == 0])
                self.assertEqual(selection[:3], other_selection[:3])

    def test_training_scaling_is_independent_of_test_features(self):
        # Predictions for an unchanged test trial cannot depend on other test rows.
        rng = np.random.default_rng(15)
        x = rng.normal(size=(100, 4)); y = np.tile([0, 1], 50)
        train, test = np.arange(80), np.arange(80, 100)
        for method in ["logistic", "LDA"]:
            p = q.fit_margin(x, y, train, test, method)
            changed = x.copy(); changed[81:] += 1e5
            other = q.fit_margin(changed, y, train, test, method)
            self.assertAlmostEqual(p[0], other[0], places=10)

    def test_silent_neurons_and_balanced_chance(self):
        y = np.r_[np.zeros(20, int), np.ones(80, int)]
        for method in ["logistic", "LDA"]:
            p = q.fit_margin(np.zeros((100, 3)), y, np.arange(70), np.arange(70, 100), method)
            np.testing.assert_array_equal(p, 0)
        self.assertEqual(q.score(y, np.zeros(100)), dict(balanced_accuracy=.5, roc_auc=.5))

    def test_exact_signflip_and_multiplicity(self):
        self.assertEqual(q.signflip_p(np.ones(6)), 2/64)
        self.assertEqual(q.signflip_p(np.zeros(6)), 1.)
        np.testing.assert_allclose(q.holm([.01, .04, .02]), [.03, .04, .04])


if __name__ == "__main__":
    unittest.main()
