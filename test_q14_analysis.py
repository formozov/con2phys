"""Scientific checks for STTC boundaries, graph definition and paired inference."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from q14_analysis import (Settings, prepare_train, tiled_fractions, sttc_matrices,
                         intertrial_intervals, positive_adjacency, fixed_density_adjacency,
                         optimize_modularity, summarize_scores, signflip_p, holm_adjust, resolve_bounds)


def brute_sttc(a, b, intervals, dt):
    """Slow independent oracle: explicit interval union and all spike distances."""
    duration = sum(right - left for left, right in intervals)
    coverage, coincidence, counts = [], [], []
    for source, target in ((a, b), (b, a)):
        tiled, coincident, count = 0., 0, 0
        for left, right in intervals:
            x = np.asarray(source)[(np.asarray(source) >= left) & (np.asarray(source) < right)]
            y = np.asarray(target)[(np.asarray(target) >= left) & (np.asarray(target) < right)]
            endpoints = sorted([(max(left, t - dt), 1) for t in x]
                               + [(min(right, t + dt), -1) for t in x])
            level, previous = 0, left
            for coordinate, change in endpoints:
                if level:
                    tiled += coordinate - previous
                level += change
                previous = coordinate
            if len(y):
                coincident += np.count_nonzero((np.abs(x[:, None] - y) <= dt).any(axis=1))
            count += len(x)
        coverage.append(tiled / duration)
        coincidence.append(coincident)
        counts.append(count)
    if min(counts) == 0:
        return np.nan
    pa, pb = np.asarray(coincidence) / counts
    ta, tb = coverage
    def term(p, t):
        return 1. if p == t == 1. else (p - t) / (1. - p * t)
    return .5 * (term(pa, tb) + term(pb, ta))


class TestQ14(unittest.TestCase):
    def test_observation_bound_mismatch_retains_all_spikes_and_is_flagged(self):
        self.assertEqual(resolve_bounds(0., 10., .1, 9.9), (0., 10., 'lfp_consistent'))
        start, stop, source = resolve_bounds(0., 10., -1., 12.)
        self.assertEqual(start, -1.)
        self.assertGreater(stop, 12.)
        self.assertEqual(source, 'estimated_spike_extension')
        self.assertEqual(resolve_bounds(0., 10., -1., 12., (-2., 13.)), (-2., 13., 'verified_override'))
        with self.assertRaises(ValueError):
            resolve_bounds(0., 10., -1., 12., (0., 10.))

    def test_q4_equivalence_full_recording(self):
        """Execute ONLY Q4's STTC definition cell on synthetic spike trains."""
        notebook = json.loads(Path('Q4.ipynb').read_text(encoding='utf-8'))
        source = next(''.join(cell['source']) for cell in notebook['cells']
                      if 'def make_sttc_matrices' in ''.join(cell['source']))
        definitions = source.split('\nsttc_matrices = make_sttc_matrices')[0]
        scope = {}
        exec(definitions, scope)
        rng = np.random.default_rng(14)
        trains = [np.sort(rng.uniform(0, 10, size=n)) for n in (12, 35, 50)]
        frame = pd.concat([pd.DataFrame(dict(spikes=train, clusters=i, brain_area=1, num_rec=1))
                           for i, train in enumerate(trains)])
        for dt in (.005, .01, .02, .05, .1):
            expected = scope['make_sttc_matrices'](frame, dt, {1: (0., 10.)})[(1, 1)]
            actual, _ = sttc_matrices(trains, [[0., 10.]], [dt])
            np.testing.assert_allclose(actual[0], expected, atol=1e-12)

    def test_disjoint_intervals_match_independent_oracle(self):
        rng = np.random.default_rng(141)
        trains = [np.sort(rng.uniform(-1, 11, 70)), np.sort(rng.uniform(-1, 11, 45))]
        intervals = np.array([[0., .15], [.2, 1.1], [2., 3.5], [8., 10.]])
        dts = [.005, .05, .1, 2.]
        actual, _ = sttc_matrices(trains, intervals, dts)
        for k, dt in enumerate(dts):
            self.assertAlmostEqual(actual[k, 0, 1], brute_sttc(*trains, intervals, dt), places=12)

    def test_excluded_gap_never_creates_a_coincidence(self):
        intervals = np.array([[0., 1.], [1.01, 2.]])
        actual, counts = sttc_matrices([np.array([.999]), np.array([1.011])], intervals, [.1])
        self.assertLess(actual[0, 0, 1], 0.)
        np.testing.assert_array_equal(counts, [1, 1])

    def test_spike_empty_intervals_still_count_as_observation_time(self):
        intervals = np.array([[0., 1.], [10., 11.]])
        prepared = prepare_train([.5], intervals)
        self.assertAlmostEqual(tiled_fractions(prepared, intervals, [.1])[0], .1)

    def test_half_open_boundaries_silence_and_saturation(self):
        intervals = np.array([[0., 1.], [2., 3.]])
        values, labels = prepare_train(np.array([0., 1., 2., 3.]), intervals)
        np.testing.assert_array_equal(values, [0., 2.])
        np.testing.assert_array_equal(labels, [0, 1])
        matrices, _ = sttc_matrices([np.array([.5]), np.array([.5]), np.array([])], [[0., 1.]], [.01, 2.])
        np.testing.assert_allclose(matrices[:, 0, 1], 1.)
        self.assertTrue(np.isnan(matrices[:, 2]).all())

    def test_trial_union_clip_and_complement(self):
        trials = pd.DataFrame(dict(trial_start=[-1., 1., 2., 7., 12.], trial_end=[.5, 3., 4., 11., 13.]))
        kept, excluded = intertrial_intervals(trials, 0., 10.)
        np.testing.assert_allclose(kept, [[.5, 1.], [4., 7.]])
        self.assertAlmostEqual(np.diff(kept, axis=1).sum() + np.diff(excluded, axis=1).sum(), 10.)
        with self.assertRaises(ValueError):
            intertrial_intervals(pd.DataFrame(dict(trial_start=[1.], trial_end=[np.nan])), 0., 10.)

    def test_graph_signs_loops_known_modularity_and_empty_network(self):
        matrix = np.array([[1., .8, -.3], [.8, 1., 0.], [-.3, 0., 1.]])
        adjacency = positive_adjacency(matrix)
        np.testing.assert_array_equal(np.diag(adjacency), 0.)
        self.assertEqual(adjacency[0, 2], 0.)
        two_triangles = np.zeros((6, 6))
        two_triangles[:3, :3] = two_triangles[3:, 3:] = 1.
        np.fill_diagonal(two_triangles, 0.)
        score = optimize_modularity(two_triangles, Settings(louvain_starts=3))
        self.assertAlmostEqual(score['q'], .5)
        self.assertEqual(score['n_communities'], 2)
        self.assertTrue(np.isnan(optimize_modularity(np.zeros((3, 3)), Settings())['q']))

    def test_fixed_density_never_adds_nonpositive_edges(self):
        adjacency = np.array([[0., .9, 0., .3], [.9, 0., .4, .2], [0., .4, 0., .1], [.3, .2, .1, 0.]])
        fixed = fixed_density_adjacency(adjacency, .5, np.random.default_rng(14))
        self.assertEqual(np.count_nonzero(np.triu(fixed, 1)), 3)
        self.assertEqual(fixed[0, 2], 0.)
        self.assertEqual(fixed[0, 1], .9)

    def test_subset_repeats_are_not_independent_mice_and_undefined_not_dropped(self):
        rows = []
        for mouse in range(1, 5):
            for area in (1, 2, 3):
                for repeat in range(3):
                    rows.append(dict(condition='full_recording', variant='matched_neurons', dt_ms=10,
                                     mouse=mouse, area=area, repeat=repeat, q=.1 * area + mouse / 100,
                                     n_neurons=5, n_edges=4, edge_density=.4, q_seed_sd=0., n_communities=2))
        rows[0]['q'] = np.nan
        per_mouse, summary, paired, _ = summarize_scores(pd.DataFrame(rows), Settings(bootstrap_repeats=100))
        self.assertTrue(np.isnan(per_mouse.loc[(per_mouse.mouse == 1) & (per_mouse.area == 1), 'q'].iloc[0]))
        self.assertTrue((summary.n_mice == 3).all())
        self.assertTrue((paired.n_mice == 3).all())
        np.testing.assert_allclose(paired.difference, [-.1, -.2, -.1])

    def test_exact_inference_and_holm(self):
        self.assertEqual(signflip_p([1., 1., 1.]), .25)
        self.assertEqual(signflip_p([0., 0.]), 1.)
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])


if __name__ == '__main__':
    unittest.main()
