"""Scientific boundary and counting checks for the alternative Q detector."""
import unittest
import numpy as np

from q3_quadratic_criterion import detect_quadratic_candidates, filter_quadratic_curve


class QuadraticCriterionTests(unittest.TestCase):
    def detect(self, q, **options):
        return detect_quadratic_candidates(q, fs=500, threshold=1, **options)

    def test_exact_threshold_and_four_peaks_qualify(self):
        q = np.zeros(80)
        q[[10, 15, 20, 25]] = 1
        events, triggers, peaks = self.detect(q)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.onset_sample.iloc[0], 10)
        self.assertEqual(events.n_peaks_first_window.iloc[0], 4)
        np.testing.assert_array_equal(peaks, [10, 15, 20, 25])
        self.assertTrue(triggers.qualified.iloc[0])

    def test_three_peaks_and_subthreshold_fourth_do_not_qualify(self):
        q = np.zeros(80)
        q[[10, 15, 20]] = 1.5
        q[25] = .999
        events, _, _ = self.detect(q)
        self.assertTrue(events.empty)

    def test_50ms_endpoint_is_excluded_but_48ms_is_included(self):
        q = np.zeros(100)
        q[[10, 15, 20, 35]] = 1.5
        self.assertTrue(self.detect(q)[0].empty)
        q[35], q[34] = 0, 1.5
        self.assertEqual(len(self.detect(q)[0]), 1)

    def test_overlapping_windows_merge_with_earliest_onset(self):
        q = np.zeros(120)
        q[np.arange(10, 61, 5)] = 2
        events, triggers, _ = self.detect(q)
        self.assertEqual(len(events), 1)
        self.assertEqual(events.onset_sample.iloc[0], 10)
        qualified = triggers.loc[triggers.qualified]
        self.assertEqual(events.stop_sample.iloc[0], qualified.window_stop_sample.max())
        self.assertEqual(events.n_triggers_merged.iloc[0], len(qualified))
        self.assertEqual(events.quadratic_diff_event_sum.iloc[0], q[10:events.stop_sample.iloc[0]].sum())

    def test_separate_bursts_remain_separate(self):
        q = np.zeros(160)
        q[[10, 15, 20, 25, 100, 105, 110, 115]] = 2
        events, _, _ = self.detect(q)
        np.testing.assert_array_equal(events.onset_sample, [10, 100])

    def test_recording_edges_and_incomplete_window(self):
        q = np.zeros(30)
        q[[10, 14, 18, 22]] = 2
        events, triggers, _ = self.detect(q)
        self.assertTrue(events.empty)
        self.assertFalse(triggers.window_complete.any())
        q = np.zeros(60)
        q[[0, 5, 10, 15, 20]] = 2
        events, _, peaks = self.detect(q)
        self.assertEqual(events.onset_sample.iloc[0], 0)
        self.assertNotIn(0, peaks)  # Endpoint is not an interior local maximum.

    def test_plateau_counts_once_and_constant_curve_does_not_qualify(self):
        q = np.zeros(80)
        q[10:25] = 2
        self.assertEqual(len(self.detect(q)[2]), 1)
        self.assertTrue(self.detect(q)[0].empty)
        self.assertTrue(self.detect(np.ones(80))[0].empty)

    def test_invalid_parameters(self):
        for q in ([0, np.nan], [-1, 0], [[0, 1]]):
            with self.assertRaises(ValueError):
                self.detect(q)
        with self.assertRaises(ValueError):
            self.detect(np.zeros(80), min_peaks=0)
        with self.assertRaises(ValueError):
            self.detect(np.zeros(80), window_ms=51)

    def test_bandpass_rejects_dc_and_slow_component_and_preserves_ripple(self):
        fs = 500
        t = np.arange(fs * 8) / fs
        slow = np.sin(2 * np.pi * 10 * t)
        ripple = np.sin(2 * np.pi * 150 * t)
        filtered = filter_quadratic_curve(5 + slow + ripple, fs)
        interior = slice(fs, -fs)
        amplitude_150 = 2 * np.mean(filtered[interior] * ripple[interior])
        amplitude_10 = 2 * np.mean(filtered[interior] * slow[interior])
        self.assertGreater(amplitude_150, .9)
        self.assertLess(abs(amplitude_10), .01)
        self.assertLess(abs(filtered[interior].mean()), .001)
        self.assertTrue((filtered < 0).any())
        self.assertLess(abs(np.argmax(np.correlate(filtered[interior], ripple[interior], mode='full'))
                            - (len(ripple[interior]) - 1)), 2)

    def test_filtered_detection_counts_positive_peaks_without_rectification(self):
        fs = 500
        t = np.arange(fs * 3) / fs
        carrier = np.sin(2 * np.pi * 150 * t)
        burst = (t >= 1) & (t < 1.12)
        raw_q = 3e-8 + 2.5e-8 * burst * carrier
        filtered = filter_quadratic_curve(raw_q, fs)
        events, _, peaks = detect_quadratic_candidates(filtered, fs, allow_signed=True)
        self.assertGreater(len(events), 0)
        self.assertTrue((filtered[peaks] >= 1e-8).all())
        self.assertTrue((events.n_peaks_first_window >= 4).all())
        self.assertTrue((np.abs(events.onset_s - 1) < .1).all())
        negative = np.zeros(100)
        negative[[10, 15, 20, 25]] = -2
        self.assertTrue(self.detect(negative, allow_signed=True)[0].empty)


if __name__ == '__main__':
    unittest.main()
