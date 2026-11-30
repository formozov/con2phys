"""Check animal isolation and trial-display exclusions in the batch extension."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import save_q3_quadratic_criterium as analysis


class AnimalExportTests(unittest.TestCase):
    def test_separate_animals_keep_identical_detection_and_audit_bad_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / 'dataset'
            results = root / 'results'
            results.mkdir()
            (results / 'config.json').write_text(json.dumps(dict(
                dataset=str(dataset), fs=500, group_size=10, band=[100, 225])))
            t = np.arange(2000) / 500
            q = 5e-8 + 3e-8 * ((t >= 1) & (t < 1.3)) * np.sin(2 * np.pi * 150 * t)
            raw = np.array([np.sqrt(q / 2), -np.sqrt(q / 2)])
            for animal in (1, 2):
                folder = dataset / str(animal)
                if animal == 2:
                    folder = folder / str(animal)
                folder.mkdir(parents=True)
                for area in (1, 2, 3):
                    np.save(folder / f'lfp_{area}.npy', raw if area != 3 else raw[:1])
                pd.DataFrame(dict(trial_start=[.1, 2, 3], stim_start=[.2, np.nan, 3.5],
                                  outcome=[.3, 2.2, 3.2], trial_end=[1.5, 2.5, 3.8])).to_csv(
                                      folder / 'trial_data.csv', index=False)
            with patch.object(analysis, 'RESULTS', results), patch.object(analysis, 'preserve_legacy'):
                one, groups, settings = analysis.detect_all(recording=1)
                two, _, _ = analysis.detect_all(recording=2)
                self.assertGreater(len(one), 0)
                self.assertEqual(settings['trial_display']['n_excluded'], 2)
                self.assertTrue((groups.loc[groups.brain_area == 3, 'n_candidates'] == 0).all())
                self.assertTrue(one.recording.eq(1).all())
                self.assertTrue(two.recording.eq(2).all())
                pd.testing.assert_frame_equal(one.drop(columns=['recording', 'input_file']),
                                              two.drop(columns=['recording', 'input_file']))
                for animal in (1, 2):
                    out = analysis.output_directory(animal)
                    audit = pd.read_csv(out / 'trial_timing_audit.csv')
                    self.assertEqual(audit.included_in_trial_display.tolist(), [True, False, False])
                    index = analysis.render_group((1, 0, 1, False, str(out)))
                    self.assertEqual(len(index), 1)
                    self.assertTrue((out / index.image.iloc[0]).is_file())
                    self.assertIn(f'recording_{animal}_', index.image.iloc[0])
                # An animal with identical channels has Q=0 and still needs valid exports.
                folder = analysis.recording_directory(dataset, 2)
                for area in (1, 2, 3):
                    np.save(folder / f'lfp_{area}.npy', raw[:1])
                empty, groups, _ = analysis.detect_all(recording=2)
                self.assertTrue(empty.empty)
                self.assertEqual(int(groups.n_candidates.sum()), 0)
                analysis.export_plots(recording=2, max_per_group=100)
                out = analysis.output_directory(2)
                self.assertTrue(pd.read_csv(out / 'examples_index.csv').empty)


if __name__ == '__main__':
    unittest.main()
