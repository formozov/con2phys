"""Independent numerical checks for the additional Q11 estimators."""
import unittest
import numpy as np
from sklearn.metrics import mutual_info_score
from threadpoolctl import threadpool_limits
import q11_methods as m


class AdditionalMethodChecks(unittest.TestCase):
    def test_information_matches_contingency_estimator_in_bits(self):
        rng = np.random.default_rng(76)
        y = rng.integers(0, 2, 300)
        code = rng.integers(0, 64, (300, 4))
        code[:, 0] = y
        code[:, 1] = 0
        actual = m.mi_columns(y, code)
        expected = [mutual_info_score(y, code[:, j])/np.log(2) for j in range(4)]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertAlmostEqual(actual[1], 0)

    def test_joint_response_can_recover_xor_information(self):
        a = np.tile([0, 0, 1, 1], 50)
        b = np.tile([0, 1, 0, 1], 50)
        y = a ^ b
        actual = m.mi_columns(y, np.column_stack([a, b, a+4*b]))
        np.testing.assert_allclose(actual, [0, 0, 1], atol=1e-12)

    def test_rbf_svm_recovers_nonlinear_xor_pattern(self):
        rng = np.random.default_rng(87)
        x = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (75, 1)).astype(float)
        y = (x[:, 0] != x[:, 1]).astype(int)
        x += rng.normal(0, .08, x.shape)
        with threadpool_limits(limits=1):
            margin = m.fit_decision(x, y, np.arange(200), np.arange(200, 300), 'SVM_RBF')
        self.assertGreater(m.decision_metrics(y[200:], margin)['balanced_accuracy'], .98)

    def test_discretization_uses_only_training_values(self):
        rng = np.random.default_rng(84)
        phase = [rng.uniform(0, 3, (200, 4, 2)) for _ in range(3)]
        original = m.discretize_phase_rates(phase, np.arange(200))
        # Move held-out values above all training values. Every nonconstant feature
        # must reach its highest code; test-fold values cannot move the thresholds.
        changed = [x.copy() for x in phase]
        for x in changed:
            x[:40] = 1000
        codes = m.discretize_phase_rates(changed, np.arange(200))
        for name in m.q.PHASES:
            np.testing.assert_array_equal(codes[name][:40], 3)
        self.assertTrue((original['all_phases'] < 64).all())

    def test_floating_arithmetic_does_not_create_false_rate_categories(self):
        rng = np.random.default_rng(86)
        phase = [np.sqrt(20+rng.normal(0, 1e-9, (200, 4, 2))) for _ in range(3)]
        y = np.tile([0, 1], 100)
        codes = m.discretize_phase_rates(phase, np.arange(200))
        for c in codes.values():
            np.testing.assert_allclose(m.mi_columns(y, c), 0, atol=1e-12)

    def test_both_decoders_recover_signal_without_outer_label_leakage(self):
        rng = np.random.default_rng(85)
        y = np.tile([0, 1], 100)
        features = {'noise': rng.normal(size=(200, 3)),
                    'signal': 4*(2*y-1)[:, None]+rng.normal(size=(200, 3))*.3}
        changed = y.copy()
        changed[:40] = 1-changed[:40]
        with threadpool_limits(limits=1):
            for method in m.METHODS:
                scores, pred, selection, _ = m.nested_decode(features, y, np.arange(200), method)
                _, other, other_selection, _ = m.nested_decode(features, changed, np.arange(200), method)
                self.assertGreater(scores['nested_selected']['balanced_accuracy'], .98)
                self.assertEqual(selection[:2], other_selection[:2])
                np.testing.assert_array_equal(pred['nested_selected'][:40], other['nested_selected'][:40])

    def test_null_baseline_and_silent_features_are_finite(self):
        y = np.tile([0, 1], 100)
        silent = [np.zeros((200, 4, 2)) for _ in range(3)]
        information = m.direct_mi(silent, y, np.arange(200), seed=8, n_perm=20)
        for values in information.values():
            np.testing.assert_array_equal(values['mi_excess_bits'], 0)
        with threadpool_limits(limits=1):
            for method in m.METHODS:
                p = m.fit_decision(np.zeros((200, 8)), y, np.arange(100), np.arange(100, 200), method)
                np.testing.assert_array_equal(p, 0)


if __name__ == '__main__':
    unittest.main()
