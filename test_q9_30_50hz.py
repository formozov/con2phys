"""Numerical and export checks for the per-channel 30-50 Hz workflow."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

import q9_30_50hz as analysis


class SpectralFits(unittest.TestCase):
    def test_known_power_law_and_inclusive_endpoints(self):
        f = np.arange(1, 101, .25)
        row, points = analysis.fit_spectrum(f, 2.5*f**-1.7)
        self.assertAlmostEqual(row['beta'], -1.7, places=9)
        self.assertAlmostEqual(row['intercept_log10'], np.log10(2.5), places=9)
        self.assertEqual(row['n_fit_bins'], 81)
        self.assertEqual(points.frequency_hz.iloc[0], 30)
        self.assertEqual(points.frequency_hz.iloc[-1], 50)
        self.assertTrue(row['converged'])

    def test_robust_line_resists_large_50hz_peak(self):
        f = np.arange(1, 101, .25)
        rng = np.random.default_rng(9)
        p = f**-2 * 10**rng.normal(0, .01, len(f))
        p[(f >= 49.5) & (f <= 50)] *= 100
        row, points = analysis.fit_spectrum(f, p)
        self.assertLess(abs(row['beta']+2), .06)
        self.assertGreater(abs(row['beta_ols']+2), .5)
        self.assertEqual(len(points), 81)
        self.assertLess(points.robust_weight.iloc[-1], .1)

    def test_bad_channel_inputs_and_sparse_spectrum(self):
        for trace in [np.ones(9000), np.zeros(100), np.full(9000, np.nan)]:
            with self.assertRaises(ValueError):
                analysis.channel_psd(trace)
        with self.assertRaises(ValueError):
            analysis.fit_spectrum(np.arange(30, 35), np.ones(5))

    def test_real_psd_channel_export_exclusions_and_cache(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/'lfp_1.npy'
            np.save(source, np.vstack([rng.normal(size=9000), np.ones(9000)]))
            out = root/'results'
            frame = analysis.process_recording(source, 7, 1, out, analysis.SETTINGS)
            good, excluded = frame.iloc[0], frame.iloc[1]
            self.assertEqual(good.status, 'ok')
            self.assertEqual(excluded.status, 'excluded')
            folder = out/good.output_folder
            payload = json.loads((folder/'fit.json').read_text())
            self.assertAlmostEqual(payload['beta'], good.beta)
            self.assertEqual(payload['n_fit_bins'], 81)
            with np.load(folder/'spectrum.npz') as spectrum:
                self.assertEqual(spectrum['frequency_hz'][-1], 250)
            previous = (folder/'fit.png').stat().st_mtime_ns
            cached = analysis.process_recording(source, 7, 1, out, analysis.SETTINGS)
            self.assertEqual(len(cached), 2)
            self.assertEqual((folder/'fit.png').stat().st_mtime_ns, previous)
            # A newly excluded channel must not keep a stale spectrum or fit image.
            np.save(source, np.ones((2, 9000)))
            excluded_frame = analysis.process_recording(source, 7, 1, out, analysis.SETTINGS)
            self.assertTrue((excluded_frame.status == 'excluded').all())
            self.assertFalse((folder/'fit.png').exists())

    def test_animal_summaries_do_not_weight_by_channel_count(self):
        rows = []
        for animal, beta, count in [(1, -1., 10), (2, -3., 1)]:
            for area in [1, 2, 3]:
                for _ in range(count):
                    rows.append(dict(animal=animal, brain_area=area, beta=beta,
                                     beta_ols=beta, r_squared=.95, status='ok'))
        rows.append(dict(animal=1, brain_area=1, beta=99, beta_ols=99,
                         r_squared=-5, status='fit_not_converged'))
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for animal in [1, 2]:
                (out/f'animal_{animal}').mkdir()
            animal_area, region = analysis.summarize_and_plot(pd.DataFrame(rows), out)
            self.assertTrue((region.mean_animal_median_beta == -2).all())
            self.assertTrue((region.total_channels == 11).all())
            self.assertEqual(animal_area.n_channels.sum(), 33)
            self.assertTrue((out/'beta_distributions_by_animal.png').exists())


class MeanBootstrap(unittest.TestCase):
    def test_holm_stepdown_known_values(self):
        np.testing.assert_allclose(analysis.holm_adjust([.04, .01, .03]), [.06, .03, .06])
        with self.assertRaises(ValueError):
            analysis.holm_adjust([np.nan])

    def test_paired_bootstrap_against_scalar_reference(self):
        values = np.array([[1., 0., 2.], [2., 3., 0.], [4., 2., 3.],
                           [8., 5., 6.], [5., 7., 9.]])
        nboot, seed = 300, 12
        boot, contrasts = analysis.paired_mean_bootstrap(values, nboot, seed, batch=nboot)
        rng_ci = np.random.default_rng(seed+1)
        indices_ci = rng_ci.integers(len(values), size=(nboot, len(values)))
        expected_boot = np.stack([values[index].mean(axis=0) for index in indices_ci])
        np.testing.assert_array_equal(boot, expected_boot)
        rng_null = np.random.default_rng(seed)
        indices_null = rng_null.integers(len(values), size=(nboot, len(values)))
        for row in contrasts.itertuples():
            difference = values[:, row.index_a]-values[:, row.index_b]
            t_observed = abs(difference.mean()/(difference.std(ddof=1)/np.sqrt(len(values))))
            null = difference-difference.mean()
            hits = 0
            for indices in indices_null:
                sampled = null[indices]
                se = sampled.std(ddof=1)/np.sqrt(len(values))
                t_null = abs(sampled.mean())/se if se > 0 else (0 if sampled.mean() == 0 else np.inf)
                hits += t_null >= t_observed
            self.assertEqual(row.null_exceedances, hits)
            self.assertEqual(row.p_bootstrap, (hits+1)/(nboot+1))
            delta = expected_boot[:, row.index_a]-expected_boot[:, row.index_b]
            np.testing.assert_allclose([row.ci_low, row.ci_high], np.quantile(delta, [.025, .975]))

    def test_equal_animal_weights_complete_pairing_and_qc(self):
        rows = []
        for animal in range(1, 6):
            for area in ([1, 2] if animal == 5 else [1, 2, 3]):
                # Different channel counts, with symmetric within-animal deviations.
                for channel, offset in enumerate(np.linspace(-.2, .2, animal+1)):
                    rows.append(dict(animal=animal, brain_area=area, channel=channel,
                        beta=-.3*animal+area*(.1+.03*animal)+offset, status='ok'))
        rows.append(dict(animal=1, brain_area=1, channel=99, beta=999, status='fit_not_converged'))
        frame = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as temp:
            result = analysis.beta_bootstrap_statistics(frame, temp, n_resamples=500, seed=9)
            self.assertEqual(result['complete_animals'].index.tolist(), [1, 2, 3, 4])
            for row in result['summary'].itertuples():
                expected = np.mean([-.3*a+row.brain_area*(.1+.03*a) for a in range(1, 5)])
                self.assertAlmostEqual(row.mean_beta, expected)
                self.assertEqual(row.n_animals, 4)
                self.assertEqual(row.n_channels, 14)
            config = json.loads((Path(temp)/'beta_bootstrap_config.json').read_text())
            self.assertEqual(config['excluded_incomplete_animals'], [5])
            self.assertEqual(config['excluded_channel_status_counts'], {'fit_not_converged': 1})
            self.assertTrue((Path(temp)/'beta_mean_bootstrap.png').is_file())
        duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            analysis.beta_bootstrap_statistics(duplicate, 'unused')

    def test_rejects_uninformative_or_invalid_bootstrap_inputs(self):
        for values in [np.ones((3, 3)), np.ones((2, 3)), [[1, np.nan], [2, 3], [3, 4]]]:
            with self.assertRaises(ValueError):
                analysis.paired_mean_bootstrap(values, 100)


if __name__ == '__main__':
    unittest.main()
