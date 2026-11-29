"""Scientific and cohort checks for the multivariate Q5 notebook."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import q5_analysis as q


class Q5Checks(unittest.TestCase):
    def test_multivariate_estimator(self):
        with threadpool_limits(limits=1):
            q.scientific_checks()

    def test_exact_inference_and_holm(self):
        self.assertEqual(q.exact_signflip(np.ones(4)), .125)
        self.assertEqual(q.exact_signflip(np.array([-1., 1., -2., 2.])), 1.)
        np.testing.assert_allclose(q.holm([.2, .01, .03]), [.2, .03, .06])

    def test_silent_neurons_preserve_estimable_population(self):
        rng = np.random.default_rng(4)
        active = rng.normal(size=(500, 3))
        population = np.column_stack([active, np.ones((500, 2))])
        scores = q.population_scores(population, 3)
        self.assertEqual(scores.shape, (500, 3))
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(ValueError):
            q.population_scores(np.column_stack([active[:, :2], np.ones((500, 3))]), 3)

    def test_audit_duplicate_cohort_and_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, out = root / 'data', root / 'out'
            out.mkdir()
            rng = np.random.default_rng(5)
            shared = [rng.normal(size=(5, 1000)) for _ in range(3)]
            for mouse in range(1, 5):
                folder = data / str(mouse) / str(mouse)
                folder.mkdir(parents=True)
                for area in (1, 2, 3):
                    lfp = shared[area-1] if mouse in (1, 2) else rng.normal(size=(5, 1000))
                    np.save(folder / f'lfp_{area}.npy', lfp)
                np.save(folder / 'spikes.npy', [-.1, 1.] if mouse == 4 else [.1, 1.])
                np.save(folder / 'clusters.npy', [1, 1])
                np.save(folder / 'brain_area.npy', dict(cluster_id=[1], brain_area=[1]))
            # Extra outer LFP copy must not create a fifth animal or an ambiguous layout error.
            np.save(data / '2' / 'lfp_1.npy', shared[0])
            qc = q.audit_inputs(data, out).set_index('mouse')
            self.assertEqual(len(qc), 4)
            self.assertEqual(qc.index[qc.eligible].tolist(), [3])
            self.assertTrue(qc.loc[[1, 2], 'duplicate_lfp'].all())
            self.assertEqual(qc.loc[4, 'out_of_clock_spikes'], 1)

    def test_mouse_weighting_and_family(self):
        # Each mouse contributes equally even when one has twice as many epochs.
        rows, qc = [], []
        for mouse, n_epochs in ((1, 10), (2, 20), (3, 10), (4, 10)):
            for epoch in range(n_epochs):
                qc.append(dict(mouse=mouse, variant='primary', epoch=epoch))
                for modality in q.MODALITIES:
                    for pair, multiplier in zip(q.PAIRS, (1, 2, 3)):
                        rows.append(dict(mouse=mouse, variant='primary', epoch=epoch, subset=0,
                                         modality=modality, pair=pair, raw_mi_bits=mouse*multiplier+.1,
                                         null_mi_bits=.1, excess_mi_bits=mouse*multiplier))
        s = replace(q.Settings(), subsets=1, bootstrap=500)
        mice, summary, comparisons, rankings, epochs = q.summarize(pd.DataFrame(rows), pd.DataFrame(qc), s)
        means = summary.loc[summary.modality == 'Spikes'].set_index('pair').mean_excess_mi_bits
        np.testing.assert_allclose(means.loc[list(q.PAIRS)], [2.5, 5., 7.5])
        self.assertEqual(len(comparisons), 9)
        self.assertTrue((rankings.largest_mean_pair == '2-3').all())
        np.testing.assert_allclose(comparisons.p_holm, q.holm(comparisons.p_raw))

    def test_complete_recording_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / '1'
            folder.mkdir()
            rng = np.random.default_rng(91)
            for area in (1, 2, 3):
                np.save(folder / f'lfp_{area}.npy', rng.normal(size=(5, 15000)))
            ids = np.arange(15)
            np.save(folder / 'brain_area.npy', dict(cluster_id=ids, brain_area=np.repeat([1, 2, 3], 5)))
            np.save(folder / 'clusters.npy', np.repeat(ids, 600))
            np.save(folder / 'spikes.npy', rng.uniform(0, 30, 15*600))
            s = replace(q.Settings(), epoch_s=2, subsets=1, surrogates=3, min_shift_s=.25)
            with threadpool_limits(limits=1):
                scores, qc, selections, units, attempted = q.analyze_recording(folder, s)
            self.assertEqual(attempted, 13)
            self.assertTrue((qc.status == 'ok').all())
            self.assertEqual(len(scores), attempted * 2 * 3 * 3)
            self.assertTrue(np.isfinite(scores.excess_mi_bits).all())
            self.assertEqual(len(selections), 3)
            self.assertEqual(len(units), 15)


if __name__ == '__main__':
    unittest.main()
