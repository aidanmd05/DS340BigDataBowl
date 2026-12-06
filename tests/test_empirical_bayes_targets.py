"""Checks for fold-safe empirical Bayes target construction."""
from importlib import import_module
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code-section'))
targets = import_module('06targets')


class EmpiricalBayesTargetTests(unittest.TestCase):
    def test_held_out_routes_do_not_change_fit_or_training_labels(self):
        rows = pd.DataFrame([
            dict(nfl_id=pid, game_id=game, draft_year=2023, route_ran='GO', route_family='vertical',
                 is_rookie_season=True, cushion_bucket='0-2', coverage_group='ZONE',
                 coverage_type='COVER_3', target_observed=0., **{
                     targets.SEP: 2. * pid + game / 10 + rep / 4})
            for pid in range(1, 5) for game in range(3) for rep in range(4)
            if pid != 4 or (game == 0 and rep == 0)
        ])
        args = ([1, 2, 3, 4], [0, 1], ['vertical'])
        y, mask, counts, _, eb = targets.build_fold_targets(
            rows, *args, min_routes=2, empirical_bayes=True)
        edited = rows.copy()
        edited.loc[edited.nfl_id.eq(3), targets.SEP] += 10
        _, new_mask, _, _, new_eb = targets.build_fold_targets(
            edited, *args, min_routes=2, empirical_bayes=True)

        self.assertEqual(eb['priors'], new_eb['priors'])
        np.testing.assert_array_equal(eb['labels'][:2], new_eb['labels'][:2])
        np.testing.assert_array_equal(mask, new_mask)
        self.assertNotEqual(eb['labels'][2, 0], new_eb['labels'][2, 0])
        center = eb['priors']['vertical']['mean']
        self.assertLess(abs(eb['labels'][2, 0] - center), abs(y[2, 0] - center))
        self.assertEqual(counts[3, 0], 1)
        self.assertFalse(mask[3, 0])
        self.assertEqual(eb['labels'][3, 0], 0.)
