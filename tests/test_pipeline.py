"""Behavior checks for leakage boundaries and the evaluation contract."""
import contextlib
from importlib import import_module
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code-section'))
import run_sections
from evaluation import (
    ALL_INPUTS, FeatureScaler, build_model_variants, make_splits,
    rookie_intervals, rookie_player_table, score_rookie,
)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Existing notebook-style audit executes on import; suppress routine tables.
        with contextlib.redirect_stdout(io.StringIO()):
            cls.setup = import_module('01setup')
            cls.reps = import_module('05rep_tensors')
            cls.clean = import_module('04cleaning_and_kinematics')
            cls.targets = import_module('06targets')
            cls.model = import_module('09model')
            cls.train = import_module('10training')
        torch.set_num_threads(1)

    def test_feature_scaler_training_only_and_all_missing(self):
        train = np.array([[1., np.nan], [3., np.nan]])
        scaler = FeatureScaler().fit(train)
        before = scaler.state()
        out = scaler.transform(np.array([[99999., 7.], [np.nan, np.nan]]))
        self.assertEqual(before, scaler.state())
        self.assertEqual(out.shape, (2, 4))
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(scaler.median.tolist(), [2., 0.])
        self.assertEqual(out[1, 0], 0.)

    def test_player_folds_disjoint_and_complete(self):
        years = np.repeat([2023, 2024, 2025], 10)
        folds = make_splits(years, {**self.setup.CFG, 'n_folds': 3})
        tested = []
        for outer, test, inner, val in folds:
            self.assertFalse(set(outer) & set(test))
            self.assertFalse(set(inner) & set(val))
            self.assertEqual(set(outer), set(inner) | set(val))
            tested.extend(test)
        self.assertEqual(sorted(tested), list(range(len(years))))

    def test_route_eligibility_excludes_sprints(self):
        route = self.setup.FAMILY_ID['route']
        sprint = self.setup.FAMILY_ID['sprint']
        reps = [dict(nfl_id=1, family_id=sprint) for _ in range(10)]
        reps += [dict(nfl_id=1, family_id=route) for _ in range(2)]
        reps += [dict(nfl_id=2, family_id=route) for _ in range(3)]
        ids, _ = rookie_player_table(reps, [1, 2], self.setup.MIN_ROUTE_REPS)
        self.assertEqual(ids, [2])

    def test_family_complete_cohort_is_optional(self):
        route = self.setup.FAMILY_ID['route']
        sprint = self.setup.FAMILY_ID['sprint']
        reps = [dict(nfl_id=pid, family_id=route) for pid in [1, 2] for _ in range(3)]
        reps.append(dict(nfl_id=2, family_id=sprint))
        ids, _ = rookie_player_table(reps, [1, 2], 3)
        self.assertEqual(ids, [1, 2])
        complete, _ = rookie_player_table(reps, [1, 2], 3, require_all_families=True)
        self.assertEqual(complete, [2])

    def test_ablation_variants_use_neural_models_and_all_13_inputs(self):
        variants = build_model_variants(pooling_sweep=True)
        expected = {
            f'{feature_set}_{pool}'
            for feature_set in ('lstm_only', 'separate_heads')
            for pool in ('mean', 'max', 'weighted', 'attention')
        }
        self.assertEqual(set(variants), expected)
        self.assertEqual(len(ALL_INPUTS), 13)
        self.assertTrue(variants['separate_heads_mean']['separate_attribute_head'])
        self.assertTrue(variants['separate_heads_mean']['use_attrs'])

    def test_ablation_cli_defaults_match_neural_threshold_and_cohort(self):
        captured = {}

        def capture(cfg, output, **kwargs):
            captured[kwargs['ablations']] = cfg

        with mock.patch('evaluation.run_evaluation', side_effect=capture):
            run_sections.main(['--evaluate', 'neural', '--output', 'unused-neural'])
            run_sections.main(['--evaluate', 'ablations', '--output', 'unused-ablations'])

        neural_cfg = captured[False]
        ablation_cfg = captured[True]
        self.assertEqual(ablation_cfg['min_routes_per_family'],
                         neural_cfg['min_routes_per_family'])
        self.assertFalse(ablation_cfg['require_all_families'])

    def test_qc_rejects_duplicate_times_and_bad_channels(self):
        base = pd.DataFrame(dict(event_id=[1]*20, nfl_id=[1]*20,
            drill_type=['SKILL_DRILLS_WR']*20, time=pd.date_range('2023-01-01', periods=20, freq='100ms'),
            s=[2.]*20, dir=[30.]*20, a=[1.]*20))
        base.loc[5, 'time'] = base.loc[4, 'time']
        d = self.clean.add_kinematics(base)
        self.assertTrue(self.clean.attempt_qc(d).iloc[0]['bad_time'])
        d.loc[0, 'acc_cent'] = np.inf
        self.assertTrue(self.clean.attempt_qc(d).iloc[0]['bad_channels'])

    def test_resampling_uses_sorted_actual_time(self):
        drill = next(iter(self.reps.DRILL_IDS))
        d = pd.DataFrame(dict(event_id=[999]*5, nfl_id=[1]*5,
            drill_type=['SKILL_DRILLS_WR']*5, drill_name=[drill]*5, draft_year=[2023]*5,
            time=pd.to_datetime([0, 100, 300, 600, 1000], unit='ms'), speed=[1., 2., 4., 7., 11.]))
        rep = self.reps.build_reps(d.iloc[::-1], T=5, channels=['speed'])[0]
        np.testing.assert_allclose(rep['x'][:, 0], [1., 3.5, 6., 8.5, 11.])
        np.testing.assert_allclose(rep['x'][:, -1], 1.)

    def test_pool_padding_and_rep_order_invariance(self):
        torch.manual_seed(5)
        h = torch.randn(2, 3, 8)
        mask = torch.ones(2, 3, dtype=torch.bool)
        padded = torch.cat([h, torch.randn(2, 4, 8) * 100], dim=1)
        pmask = torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], dim=1)
        for kind in ['mean', 'max', 'weighted', 'attention']:
            pool = self.model.Pool(kind, 8).eval()
            with torch.no_grad():
                expected = pool(h, mask)
                torch.testing.assert_close(pool(padded, pmask), expected)
                torch.testing.assert_close(pool(h[:, [2, 0, 1]], mask), expected)

    def test_global_validation_loss_uses_observation_count(self):
        class Echo(torch.nn.Module):
            def forward(self, b):
                return b['prediction']
        batches = [dict(prediction=torch.tensor([[1.]]), y=torch.tensor([[0.]]),
                        ym=torch.tensor([[1.]])),
                   dict(prediction=torch.tensor([[3.], [3.]]), y=torch.zeros(2, 1),
                        ym=torch.ones(2, 1))]
        self.assertAlmostEqual(self.train.eval_loss(Echo(), batches), 19 / 3, places=6)

    def test_scoring_rejects_missing_predictions_and_handles_constants(self):
        y = np.ones((6, 3), dtype=np.float32)
        mask = np.ones_like(y, dtype=bool)
        result = score_rookie(y.copy(), y, mask)
        self.assertTrue(result['r2'].isna().all())
        pred = y.copy()
        pred[0, 0] = np.nan
        with self.assertRaises(ValueError):
            score_rookie(pred, y, mask)
        mask[0, 0] = 0
        self.assertEqual(score_rookie(pred, y, mask).iloc[0]['n'], 5)

    def test_paired_bootstrap_identical_models_have_zero_difference(self):
        y = np.tile(np.arange(8, dtype=np.float32)[:, None], (1, 3))
        metrics = rookie_intervals({'lstm_only_mean': y, 'lstm_plus_combine_mean': y.copy()},
                                   y, np.ones_like(y, dtype=bool), 12)
        paired = metrics.loc[metrics.comparison]
        self.assertEqual(len(paired), 9)
        np.testing.assert_allclose(paired[['value', 'ci_low', 'ci_high']], 0.)

    def test_model_ignores_padded_reps(self):
        torch.manual_seed(2)
        cfg = {**self.setup.CFG, 'hidden':8, 'pool':'attention', 'per_family_encoders':True}
        model = self.model.PlayerModel(4, 2, 2, 3, cfg).eval()
        batch = dict(x=torch.randn(1, 2, 5, 4), drill=torch.tensor([[0, 1]]),
                     fam=torch.tensor([[0, 1]]), mask=torch.ones(1, 2, dtype=torch.bool),
                     attrs=torch.randn(1, 2))
        padded = dict(batch)
        padded['x'] = torch.cat([batch['x'], torch.randn(1, 2, 5, 4) * 100], dim=1)
        for key in ['drill', 'fam']:
            padded[key] = torch.cat([batch[key], torch.zeros(1, 2, dtype=torch.long)], dim=1)
        padded['mask'] = torch.tensor([[True, True, False, False]])
        with torch.no_grad():
            torch.testing.assert_close(model(batch), model(padded))


if __name__ == '__main__':
    unittest.main()
