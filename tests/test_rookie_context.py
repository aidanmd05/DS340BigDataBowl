"""[AI-SCAFFOLD] Data-only contextual scoring contract checks."""
from importlib import import_module
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code-section'))
targets = import_module('06targets')
prepare_rows = targets.prepare_rows
ContextReference = targets.ContextReference
summarize = targets.summarize
save_arrays = targets.save_arrays
SEP = targets.SEP


class RookieContextTests(unittest.TestCase):
    def fixtures(self):
        players=pd.DataFrame(dict(nfl_id=[1,2,3],draft_year=[2023,2024,2023],nfl_position=['WR']*3))
        games=pd.DataFrame(dict(game_id=[10,11,12],season=[2023,2024,2023],season_type=['REG','REG','PRE']))
        play=pd.DataFrame(dict(game_id=[10,11,11,12,10],play_id=[1,2,3,4,5],nfl_id=[1,1,2,1,3],
            route_ran=['GO']*5, separation_at_pass_forward=[1.,3.,np.nan,9.,5.],
            cushion=[1.,1.,1.,1.,np.nan],team_coverage_man_zone=['MAN']*5,
            team_coverage_type=['COVER_1_MAN']*5,target=[True,False,True,False,False]))
        return play,players,games

    def test_reference_all_seasons_rookie_filter_and_regular_season(self):
        rows=prepare_rows(*self.fixtures())
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[rows.is_rookie_season].play_id.tolist(),[1,3,5])
        self.assertEqual(rows.loc[rows.play_id.eq(5),'cushion_bucket'].iloc[0],'UNKNOWN')

    def test_target_denominator_includes_missing_separation(self):
        rows=prepare_rows(*self.fixtures())
        model=ContextReference().fit(rows)
        root=model.bucket_table().query('level == 0').iloc[0]
        self.assertEqual(root.n_separation,3)
        self.assertEqual(root.n_target,4)
        self.assertEqual(root.raw_target_rate,.5)
        scored=model.transform(rows)
        self.assertTrue(scored.expected_target_probability.between(0,1).all())
        missing=scored[scored[SEP].isna()].iloc[0]
        self.assertTrue(np.isnan(missing.separation_percentile))
        self.assertTrue(np.isfinite(missing.expected_target_probability))

    def test_midrank_ties_and_z_moments(self):
        rows=prepare_rows(*self.fixtures()).iloc[[0]].copy()
        rows=pd.concat([rows]*3,ignore_index=True)
        rows['nfl_id']=[1,2,3]
        rows[SEP]=[1.,2.,3.]
        model=ContextReference().fit(rows)
        scored=model.transform(rows)
        np.testing.assert_allclose(scored.separation_percentile,[100/6,50,500/6])
        np.testing.assert_allclose(scored.separation_z,[-np.sqrt(1.5),0,np.sqrt(1.5)])
        self.assertTrue(np.isfinite(model.bucket_table().context_sep_std).all())

    def test_unseen_context_falls_back_and_zero_variance_no_infinite_z(self):
        rows=prepare_rows(*self.fixtures()).iloc[[0]].copy()
        model=ContextReference().fit(rows)
        unseen=rows.copy();unseen['coverage_type']='UNSEEN';unseen['cushion_bucket']='8-10'
        scored=model.transform(unseen).iloc[0]
        self.assertEqual(scored.sep_reference_level,0)
        self.assertTrue(np.isnan(scored.separation_z))
        self.assertEqual(scored.separation_percentile,50.)
        self.assertEqual(scored.expected_target_probability,1.)

    def test_summary_and_masked_arrays_do_not_treat_missing_as_zero(self):
        rows=prepare_rows(*self.fixtures())
        scored=ContextReference().fit(rows).transform(rows[rows.is_rookie_season].copy())
        summary=summarize(scored,min_routes=2)
        with tempfile.TemporaryDirectory() as folder:
            save_arrays(summary,[1,2,3,4],['GO'],Path(folder),min_routes=2)
            data=np.load(Path(folder)/'rookie_targets.npz',allow_pickle=False)
            self.assertEqual(data['y'].shape,(4,4,5))
            self.assertFalse(data['mask'].any())
            self.assertTrue(np.isfinite(data['y']).all())
            self.assertTrue((data['counts'][3]==0).all())

    def test_sparse_bucket_is_shrunk_toward_parent(self):
        rows=prepare_rows(*self.fixtures())
        model=ContextReference().fit(rows)
        score=model.transform(rows).iloc[0]
        self.assertGreater(score.target_bucket_weight,0)
        self.assertLess(score.target_bucket_weight,1)
        self.assertGreater(score.expected_target_probability,0)
        self.assertLess(score.expected_target_probability,1)

    def test_cushion_edges_and_duplicate_rejection(self):
        play,players,games=self.fixtures()
        play=play.iloc[[0]*7].copy().reset_index(drop=True)
        play['play_id']=np.arange(7)
        play['cushion']=[0.,2.,4.,6.,8.,10.,-1.]
        rows=prepare_rows(play,players,games)
        self.assertEqual(rows.cushion_bucket.tolist(),['0-2','2-4','4-6','6-8','8-10','10+','UNKNOWN'])
        with self.assertRaises(ValueError):
            prepare_rows(pd.concat([play,play]),players,games)


if __name__=='__main__':
    unittest.main()
