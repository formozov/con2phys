"""Checks for Q3 candidate qualification, counts and event boundaries."""
import unittest

import numpy as np
import pandas as pd

from q3_swr import candidates_from_envelope, detect_swr, qualify_candidates


class SWRCandidateTests(unittest.TestCase):
    def test_excursions_include_recording_edges_and_exclusive_stops(self):
        envelope = np.array([4., 4., 0., 0., 8., 0., 0., 4.])
        candidates, sd = candidates_from_envelope(envelope, fs=1000, lower_sd=.5)
        np.testing.assert_array_equal(candidates.start_sample, [0, 4, 7])
        np.testing.assert_array_equal(candidates.stop_sample, [2, 5, 8])
        np.testing.assert_array_equal(candidates.peak_sample, [0, 4, 7])
        np.testing.assert_allclose(candidates.peak_sd, [4 / sd, 8 / sd, 4 / sd])
        np.testing.assert_allclose(candidates.duration_ms, [2, 1, 1])

    def test_peak_threshold_is_strict_and_merging_preserves_peak(self):
        candidates, _ = candidates_from_envelope(
            [0., 4., 0., 8., 0., 4., 0.], fs=1000, lower_sd=.1)
        cutoff = candidates.peak_sd.iloc[0]
        passing, events = qualify_candidates(candidates, 1000, lower_sd=.1, upper_sd=cutoff)
        self.assertEqual(len(passing), 1)  # Equality is excluded.
        self.assertEqual(events.peak_sample.iloc[0], 3)
        passing, events = qualify_candidates(candidates, 1000, lower_sd=.1, upper_sd=.2)
        self.assertEqual(len(passing), 3)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.n_candidates_merged.iloc[0], 3)
        self.assertEqual(events.peak_sample.iloc[0], 3)
        self.assertEqual(events.start_sample.iloc[0], 1)
        self.assertEqual(events.stop_sample.iloc[0], 6)

    def test_merge_gap_equality_stays_separate(self):
        candidates, _ = candidates_from_envelope([0., 4., 0., 8., 0.], 1000, .1)
        _, events = qualify_candidates(candidates, 1000, lower_sd=.1, upper_sd=.2, merge_gap_ms=1)
        self.assertEqual(len(events), 2)
        _, events = qualify_candidates(candidates, 1000, lower_sd=.1, upper_sd=.2, merge_gap_ms=1.01)
        self.assertEqual(len(events), 1)

    def test_constant_signal_and_high_threshold_return_countable_empty_tables(self):
        events, signals = detect_swr(np.zeros(1000), 500, band=(100, 225), sg_window_ms=15)
        self.assertTrue(events.empty)
        self.assertTrue(signals['passing_candidates'].empty)
        self.assertEqual(signals['envelope_sd'], 0)
        candidates, _ = candidates_from_envelope([0., 4., 0., 8., 0.], 1000, .1)
        passing, merged = qualify_candidates(candidates, 1000, lower_sd=.1, upper_sd=1e6)
        self.assertTrue(passing.empty)
        self.assertTrue(merged.empty)
        self.assertIn('n_candidates_merged', merged)

    def test_original_threshold_rule_matches_full_detector_and_sweep_is_nested(self):
        fs = 500
        t = np.arange(fs * 20) / fs
        rng = np.random.default_rng(3)
        x = rng.normal(0, .1, t.size)
        for onset in (2, 8, 15):
            x += 5 * np.sin(2 * np.pi * 150 * t) * np.exp(-((t - onset) / .04) ** 2)
        events, signals = detect_swr(x, fs, band=(100, 225), sg_window_ms=15)
        env = signals['envelope']
        sd = env.std(ddof=1)
        edges = np.diff(np.r_[False, env > 2 * sd, False].astype(np.int8))
        reference = []
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if env[start:stop].max() > 5 * sd:
                if reference and (start - reference[-1][1]) / fs < .015:
                    reference[-1][1] = stop
                else:
                    reference.append([start, stop])
        np.testing.assert_array_equal(events[['start_sample', 'stop_sample']], reference)
        self.assertEqual(len(events), 3)
        np.testing.assert_allclose(events.peak_s, [2, 8, 15], atol=.02)
        counts = [len(qualify_candidates(signals['candidates'], fs, upper_sd=threshold)[0])
                  for threshold in (3, 4, 5, 6)]
        self.assertEqual(counts, sorted(counts, reverse=True))
        pd.testing.assert_frame_equal(signals['passing_candidates'],
                                      qualify_candidates(signals['candidates'], fs)[0])

    def test_invalid_parameters_are_rejected(self):
        for kwargs in (dict(fs=0), dict(fs=500, band=(100, 300)),
                       dict(fs=500, upper_sd=2), dict(fs=500, merge_gap_ms=-1)):
            options = dict(fs=500, band=(100, 225), sg_window_ms=15)
            options.update(kwargs)
            with self.assertRaises(ValueError):
                detect_swr(np.zeros(1000), **options)


if __name__ == '__main__':
    unittest.main()
