"""Scientific checks for the exploratory Q6 paired bootstrap."""
import unittest
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from q6_analysis import Q6_OPTIONS
from q6_bootstrap import analyze, paired_bootstrap_t


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.values = rng.normal(size=(15, 1)) + rng.normal(size=(15, 3)) * .1 + [0, .2, .3]
        self.frame = pd.DataFrame([
            dict(num_rec=i + 1, direction=direction, value=self.values[i, j],
                 cohort='primary', variant='all_fits_descriptive', scope='spikes->LFP')
            for i in range(15) for j, direction in enumerate(Q6_OPTIONS)])

    def test_null_distribution_matches_direct_reference_and_sign_reversal(self):
        d = np.array([[-.02, .04], [.01, -.03], [.03, .07], [.04, .01], [.09, .02]])
        t, p, counts = paired_bootstrap_t(d, 1500, 7, batch=1500)
        draw = (d - d.mean(axis=0))[np.random.default_rng(7).integers(5, size=(1500, 5))]
        with np.errstate(divide='ignore', invalid='ignore'):
            null_t = np.abs(draw.mean(axis=1) / (draw.std(axis=1, ddof=1) / np.sqrt(5)))
        expected = (null_t >= np.abs(t)).sum(axis=0)
        np.testing.assert_array_equal(counts, expected)
        np.testing.assert_allclose(p, (expected + 1) / 1501)
        reversed_t, reversed_p, _ = paired_bootstrap_t(-d, 1500, 7)
        np.testing.assert_allclose(reversed_t, -t)
        np.testing.assert_array_equal(reversed_p, p)

    def test_pairing_cancels_shared_mouse_offsets_and_holm_matches_statsmodels(self):
        original = analyze(self.frame, 2000)
        shifted = self.frame.copy()
        shifted['value'] += shifted.num_rec * 10
        changed = analyze(shifted, 2000)
        cols = ['difference', 'ci_low', 'ci_high', 'p_bootstrap', 'p_holm']
        np.testing.assert_allclose(original['comparisons'][cols], changed['comparisons'][cols], atol=1e-12)
        np.testing.assert_allclose(original['summary']['mean'], self.values.mean(axis=0))
        pairs = list(combinations(range(3), 2))
        expected = [(self.values[:, i] - self.values[:, j]).mean() for i, j in pairs]
        np.testing.assert_allclose(original['comparisons'].difference, expected)
        np.testing.assert_allclose(original['comparisons'].p_holm,
                                   multipletests(original['comparisons'].p_bootstrap, method='holm')[1])

    def test_complete_case_cohort_and_all_fit_selection(self):
        extra = self.frame.copy()
        extra['variant'] = 'qualified_only'
        extra['value'] = 1e6
        incomplete = self.frame.drop(self.frame[(self.frame.num_rec == 3)
                                                & self.frame.direction.eq('3->1')].index)
        result = analyze(pd.concat([incomplete, extra]), 1000)
        self.assertNotIn(3, result['mice'].index)
        self.assertTrue(result['comparisons'].n_mice.eq(14).all())
        self.assertTrue(result['summary']['mean'].lt(1e6).all())

    def test_invalid_and_degenerate_inputs(self):
        with self.assertRaisesRegex(ValueError, 'one saved median'):
            analyze(pd.concat([self.frame, self.frame.iloc[:1]]), 100)
        with self.assertRaisesRegex(ValueError, 'variation'):
            paired_bootstrap_t(np.zeros((15, 3)), 100)
        with self.assertRaisesRegex(ValueError, 'three complete mice'):
            analyze(self.frame[self.frame.num_rec < 3], 100)


if __name__ == '__main__':
    unittest.main()
