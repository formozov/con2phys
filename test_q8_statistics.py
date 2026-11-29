"""Scientific checks for Q8's paired tests, Holm correction and cohort selection."""
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


notebook = json.loads(Path(__file__).with_name('Q8_phase_locking.ipynb').read_text(encoding='utf-8'))
statistics_source = next(''.join(cell['source']) for cell in notebook['cells']
                         if cell.get('id') == 'q8-statistical-functions')
namespace = {}
exec(compile(statistics_source, 'Q8:statistics', 'exec'), namespace)
paired_area_statistics = namespace['paired_area_statistics']


class Q8StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.values = np.array([
            [0.01, 0.02, 0.04], [0.02, 0.01, 0.06],
            [0.00, 0.03, 0.02], [0.02, 0.04, 0.07],
            [0.01, 0.02, 0.08], [0.03, 0.01, 0.05],
        ])
        self.paired = pd.DataFrame(self.values, columns=[1, 2, 3])

    def test_exact_p_values_match_enumeration_and_holm_matches_hand_calculation(self):
        result = paired_area_statistics(self.paired)
        signs = np.array(list(itertools.product([-1, 1], repeat=len(self.paired))))
        for row, (i, j) in zip(result.itertuples(), itertools.combinations(range(3), 2)):
            differences = self.values[:, j] - self.values[:, i]
            reference = np.abs((signs * differences).mean(axis=1))
            expected = np.mean(reference >= abs(differences.mean()) - 1e-14)
            self.assertAlmostEqual(row.p_raw, expected)
            self.assertAlmostEqual(row.difference, differences.mean())
            self.assertTrue(row.exact)
            self.assertEqual(row.n_permutations, 64)
        order = np.argsort(result.p_raw.to_numpy())
        adjusted_sorted = np.minimum(1, np.maximum.accumulate(
            result.p_raw.to_numpy()[order] * np.arange(3, 0, -1)))
        np.testing.assert_allclose(result.p_holm.to_numpy()[order], adjusted_sorted)
        np.testing.assert_array_equal(result.significant_holm, result.p_holm <= 0.05)

    def test_recording_offsets_cancel_and_reversing_contrasts_preserves_p_values(self):
        original = paired_area_statistics(self.paired)
        shifted = paired_area_statistics(self.paired.add(np.arange(6) * 0.04, axis=0))
        reversed_result = paired_area_statistics(-self.paired)
        for column in ['difference', 'p_raw', 'p_holm']:
            np.testing.assert_allclose(original[column], shifted[column], atol=1e-14)
        np.testing.assert_allclose(original.p_holm, reversed_result.p_holm)
        np.testing.assert_allclose(original.difference, -reversed_result.difference)

    def test_identical_areas_have_no_evidence_for_a_difference(self):
        result = paired_area_statistics(self.paired.mul(0))
        np.testing.assert_array_equal(result.p_raw, 1)
        np.testing.assert_array_equal(result.p_holm, 1)
        self.assertFalse(result.significant_holm.any())

    def test_monte_carlo_is_reproducible_and_has_nonzero_p_values(self):
        rng = np.random.default_rng(1)
        frame = pd.DataFrame(rng.normal(0, 0.001, (21, 3)) + [0, 0.01, 0.1], columns=[1, 2, 3])
        first = paired_area_statistics(frame, n_resamples=199, seed=3)
        second = paired_area_statistics(frame, n_resamples=199, seed=3)
        pd.testing.assert_frame_equal(first, second)
        self.assertFalse(first.exact.any())
        self.assertTrue((first.n_permutations == 199).all())
        self.assertTrue((first.p_raw > 0).all())

    def test_incomplete_recordings_are_removed_jointly_before_testing(self):
        cell_source = ''.join(notebook['cells'][4]['source']).split(
            'grouped, paired, summary, comparisons = summarize(MIN_SPIKES)')[0]
        frame = self.paired.rename_axis('recording').reset_index().melt(
            id_vars='recording', var_name='brain_area', value_name='PPC')
        frame = frame[~((frame.recording == 0) & (frame.brain_area == 2))].copy()
        frame['PLV'] = 0.2
        frame['cluster_id'] = np.arange(len(frame))
        frame['n_spikes'] = 100
        context = dict(namespace, units=frame, AREAS=[1, 2, 3], SEED=42, ALPHA=0.05, N_PERMUTATIONS=99999)
        exec(compile(cell_source, 'Q8:summarize', 'exec'), context)
        _, paired, summary, comparisons = context['summarize'](50)
        self.assertNotIn(0, paired.index)
        self.assertTrue((comparisons.n_recordings == 5).all())
        self.assertTrue((summary.n_recordings == 5).all())
        expected = paired_area_statistics(self.paired.drop(index=0))
        np.testing.assert_allclose(comparisons.p_holm, expected.p_holm)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'complete recordings'):
            paired_area_statistics(self.paired.iloc[:1])
        with self.assertRaisesRegex(ValueError, 'finite'):
            paired_area_statistics(self.paired.replace(0.01, np.nan))
        with self.assertRaisesRegex(ValueError, 'unique'):
            paired_area_statistics(pd.concat([self.paired, self.paired.iloc[:1]]))


if __name__ == '__main__':
    unittest.main()
