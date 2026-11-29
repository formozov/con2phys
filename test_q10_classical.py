"""Scientific checks for the self-contained final/Q10.ipynb implementation."""
from itertools import combinations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests


notebook = json.loads((Path(__file__).parent / 'final' / 'Q10.ipynb').read_text(encoding='utf-8'))
namespace = dict(np=np, pd=pd, Path=Path, hashlib=hashlib, combinations=combinations, minimize_scalar=minimize_scalar,
    multipletests=multipletests, AREAS=(1, 2, 3), TAU_BOUNDS_MS=(5.0, 2000.0), MIN_R2=0.5,
    MIN_VALID_FRACTION=0.8, ALPHA=0.05)
for cell in notebook['cells']:
    if cell.get('id') in ('q10-classical-data-functions', 'q10-classical-fit-functions',
                          'q10-classical-statistics-functions'):
        exec(compile(''.join(cell['source']), cell['id'], 'exec'), namespace)


class ClassicalTimescaleChecks(unittest.TestCase):
    def test_identical_duplicate_recordings_are_counted_once_and_conflicts_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            direct, nested = data / '12', data / '12' / '12'
            nested.mkdir(parents=True)
            for name in ('spikes.npy', 'clusters.npy', 'brain_area.npy', 'trial_data.csv'):
                (direct / name).write_bytes(b'identical input')
                (nested / name).write_bytes(b'identical input')
            self.assertEqual(namespace['discover_recordings'](data), [nested.resolve()])
            (direct / 'spikes.npy').write_bytes(b'conflicting input')
            with self.assertRaisesRegex(ValueError, 'Conflicting duplicate'):
                namespace['discover_recordings'](data)

    def test_25ms_correlations_match_direct_pearson_for_every_lag(self):
        x = np.random.default_rng(1).poisson(2, size=(100, 20, 2)).astype(float)
        curves, pairs = namespace['lag_autocorrelation'](x, 16)
        self.assertEqual(curves.shape, (2, 16))
        for unit in range(2):
            for lag in range(1, 17):
                expected = np.mean([pearsonr(x[:, i, unit], x[:, i+lag, unit]).statistic
                                    for i in range(20-lag)])
                self.assertAlmostEqual(curves[unit, lag-1], expected, places=12)
                self.assertEqual(pairs[unit, lag-1], 20-lag)

    def test_known_timescales_recovered_and_invalid_decays_rejected(self):
        lag = np.arange(25, 401, 25)
        for tau in (35, 100, 300):
            fit = namespace['fit_decay'](lag, .2*np.exp(-lag/tau)+.04)
            self.assertTrue(fit['accepted'])
            self.assertAlmostEqual(fit['tau_ms'], tau, places=3)
            self.assertEqual(fit['n_lags'], 16)
        for curve in (np.ones(16)*.1, np.arange(16)*.01, .2*np.exp(-lag/30000)+.04):
            fit = namespace['fit_decay'](lag, curve)
            self.assertFalse(fit['accepted'])
            self.assertTrue(np.isnan(fit['tau_ms']))

    def test_simulated_120ms_autocorrelation_recovery(self):
        rng = np.random.default_rng(4)
        coefficient = np.exp(-25/120)
        x = rng.normal(size=(15000, 20, 1))
        for i in range(1, 20):
            x[:, i] = coefficient*x[:, i-1] + np.sqrt(1-coefficient**2)*x[:, i]
        curves, _ = namespace['lag_autocorrelation'](x, 16)
        fit = namespace['fit_decay'](np.arange(25, 401, 25), curves[0])
        self.assertTrue(fit['accepted'])
        self.assertLess(abs(fit['tau_ms']-120), 10)

    def test_baseline_exclusions_and_half_open_25ms_bins(self):
        trials = pd.DataFrame(dict(trial_start=[0, 2, 4, 6], stim_start=[1, 2.3, 5, 5],
            outcome=[1.2, 2.5, 5.2, 6.2], trial_end=[1.5, 3, 5.5, 6.5]))
        starts, qc = namespace['baseline_trials'](trials, 0, 10, .5)
        np.testing.assert_array_equal(starts, [.5, 4.5])
        self.assertEqual(qc.status.tolist(), ['ok', 'short_foreperiod', 'ok', 'invalid_event_order'])
        counts = namespace['bin_trials']([np.array([.5, .525, .55, 1.])], np.array([.5]), .5, .025)
        np.testing.assert_array_equal(counts[0, :4, 0], [1, 1, 1, 0])
        self.assertEqual(counts.sum(), 3)

    @staticmethod
    def frame():
        rows = []
        for rec in range(4):
            for area in (1, 2, 3):
                for lag in np.arange(25, 401, 25):
                    rows.append(dict(recording=rec, brain_area=area, lag_ms=lag,
                        acf=(.15+rec*.01)*np.exp(-lag/100)+area*.01))
        return pd.DataFrame(rows)

    def test_complete_cohort_removes_missing_area_lag_jointly(self):
        frame = self.frame()
        frame = frame[~((frame.recording == 0) & (frame.brain_area == 2) & (frame.lag_ms == 50))]
        lag, values, cohort = namespace['complete_curves'](frame)
        self.assertEqual(values.shape, (3, 3, 16))
        self.assertFalse(cohort.set_index('recording').loc[0, 'included'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            namespace['complete_curves'](pd.concat([frame, frame.iloc[:1]]))

    def test_bootstrap_refits_pooled_curves_without_selecting_recording_fits(self):
        cfg = dict(fit_start_ms=25, max_lag_ms=400)
        summary, comparisons, _, cohort, fits, draws = namespace['analyze_variant'](
            self.frame(), cfg, n_boot=20, n_permutations=15)
        np.testing.assert_allclose(summary.tau_ms, 100, atol=.001)
        np.testing.assert_allclose(draws, 100, atol=.001)
        np.testing.assert_allclose(comparisons.difference_ms, 0, atol=.001)
        self.assertTrue(cohort.included.all())
        self.assertEqual(len(fits), 12)
        self.assertTrue((comparisons.n_recordings == 4).all())
        self.assertTrue((summary.bootstrap_valid_fraction == 1).all())

    def test_exact_paired_curve_swaps_and_reversal(self):
        lags = np.arange(25, 401, 25)
        curves = np.array([.2*np.exp(-lags/tau)+.02 for tau in (40, 80, 140)])
        values = np.repeat(curves[None], 4, axis=0)
        cfg = dict(fit_start_ms=25, max_lag_ms=400)
        result = namespace['paired_curve_permutation'](values, lags, 0, 2, cfg)
        reverse = namespace['paired_curve_permutation'](values, lags, 2, 0, cfg)
        self.assertTrue(result['exact'])
        self.assertEqual(result['n_permutations'], 16)
        self.assertEqual(result['undefined_permutations'], 0)
        self.assertAlmostEqual(result['p_raw'], 2/16)
        self.assertEqual(result['p_raw'], reverse['p_raw'])

    def test_holm_keeps_all_three_hypotheses_when_one_is_unestimable(self):
        frame = pd.DataFrame(dict(p_raw=[.01, np.nan, .04]))
        result = namespace['holm_with_unestimable'](frame)
        np.testing.assert_allclose(result.p_holm.iloc[[0, 2]], [.03, .08])
        self.assertTrue(np.isnan(result.p_holm.iloc[1]))
        self.assertEqual(result.significant_holm.tolist(), [True, False, False])

    def test_invalid_area_prevents_a_uniquely_shortest_claim(self):
        summary = pd.DataFrame(dict(brain_area=[1, 2, 3], tau_ms=[70, np.nan, 35],
                                     reliable=[True, False, True]))
        comparisons = pd.DataFrame(dict(area_a=[1, 1, 2], area_b=[2, 3, 3],
            difference_ms=[np.nan, -35, np.nan], significant_holm=[False, True, False]))
        answer = namespace['answer_text'](summary, comparisons)
        self.assertIn('Area 3 has the shortest reliable point estimate', answer)
        self.assertIn('does not establish a uniquely shortest area', answer)
        self.assertIn('unavailable for area(s) 2', answer)


if __name__ == '__main__':
    unittest.main()
