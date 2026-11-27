"""Scientific checks for animal pairing, null resampling and family correction."""
import unittest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from statsmodels.stats.multitest import multipletests

_notebook = json.loads(Path(__file__).with_name('Q4.ipynb').read_text(encoding='utf-8'))
_source = next(''.join(cell['source']) for cell in _notebook['cells']
               if cell.get('id') == 'q4-statistical-functions')
_statistics = {}
exec(compile(_source, 'Q4.ipynb:statistical-functions', 'exec'), _statistics)
paired_bootstrap_t = _statistics['paired_bootstrap_t']
paired_sttc_bootstrap = _statistics['paired_sttc_bootstrap']


class Q4StatisticsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        shared = rng.normal(0, 0.07, 18)
        self.values = shared[:, None] + rng.normal(0, 0.015, (18, 3)) + [0, 0.07, 0.02]
        self.frame = pd.DataFrame(self.values, columns=[1, 2, 3]).rename_axis('num_rec').reset_index().melt(
            id_vars='num_rec', var_name='brain_area', value_name='mean_STTC',
        )

    def test_paired_effects_and_intervals_match_direct_difference_bootstrap(self):
        summary, contrasts, wide, cohort = paired_sttc_bootstrap(self.frame, n_resamples=3000)
        np.testing.assert_allclose(summary.mean_STTC, self.values.mean(axis=0))
        differences = self.values[:, 1] - self.values[:, 0]
        row = contrasts.iloc[0]
        self.assertAlmostEqual(row.mean_difference, differences.mean())
        direct = bootstrap((differences,), np.mean, n_resamples=3000,
                           batch=2000, method='BCa', rng=np.random.default_rng(4))
        np.testing.assert_allclose([row.CI95_lower, row.CI95_upper], direct.confidence_interval)
        self.assertEqual(wide.shape, (18, 3))
        self.assertTrue(cohort.included.all())
        np.testing.assert_allclose(contrasts.p_holm, multipletests(contrasts.p_bootstrap, method='holm')[1])

    def test_common_animal_offsets_cancel_in_paired_contrasts(self):
        _, original, _, _ = paired_sttc_bootstrap(self.frame, n_resamples=2000)
        shifted = self.frame.copy()
        offsets = np.linspace(-0.2, 0.2, 18)
        shifted['mean_STTC'] += shifted.num_rec.map(dict(enumerate(offsets)))
        _, changed, _, _ = paired_sttc_bootstrap(shifted, n_resamples=2000)
        np.testing.assert_allclose(original[['mean_difference', 'CI95_lower', 'CI95_upper']],
                                   changed[['mean_difference', 'CI95_lower', 'CI95_upper']], atol=1e-14)
        np.testing.assert_allclose(original.p_bootstrap, changed.p_bootstrap)

    def test_null_bootstrap_matches_explicit_reference(self):
        d = np.array([-0.02, 0.01, 0.03, 0.04, 0.09])[:, None]
        t, p, exceedances = paired_bootstrap_t(d, n_resamples=1500, seed=7, batch=1500)
        resampled = (d - d.mean(axis=0))[np.random.default_rng(7).integers(0, 5, (1500, 5))]
        means = resampled.mean(axis=1)
        errors = resampled.std(axis=1, ddof=1) / np.sqrt(5)
        with np.errstate(divide='ignore', invalid='ignore'):
            reference = np.abs(means / errors)
        reference[(errors == 0) & (means == 0)] = 0
        expected = (reference >= np.abs(t)).sum(axis=0)
        np.testing.assert_array_equal(exceedances, expected)
        np.testing.assert_allclose(p, (expected + 1) / 1501)
        flipped = paired_bootstrap_t(-d, n_resamples=1500, seed=7, batch=1500)
        np.testing.assert_allclose(flipped[0], -t)
        np.testing.assert_array_equal(flipped[1], p)

    def test_missing_animal_is_removed_from_all_areas_and_reported(self):
        frame = self.frame.drop(self.frame[(self.frame.num_rec == 3) & (self.frame.brain_area == 2)].index)
        summary, contrasts, wide, cohort = paired_sttc_bootstrap(frame, n_resamples=1000)
        self.assertNotIn(3, wide.index)
        self.assertEqual(summary.n_animals.tolist(), [17, 17, 17])
        self.assertTrue((contrasts.n_animals == 17).all())
        self.assertFalse(cohort.set_index('num_rec').loc[3, 'included'])

    def test_invalid_or_degenerate_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'one mean_STTC'):
            paired_sttc_bootstrap(pd.concat([self.frame, self.frame.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, 'variation'):
            paired_bootstrap_t(np.zeros((18, 3)))
        with self.assertRaisesRegex(ValueError, 'at least three'):
            paired_sttc_bootstrap(self.frame[self.frame.num_rec < 2])
        invalid = self.frame.copy()
        invalid.loc[0, 'mean_STTC'] = np.inf
        with self.assertRaisesRegex(ValueError, 'Infinite'):
            paired_sttc_bootstrap(invalid)


if __name__ == '__main__':
    unittest.main()
