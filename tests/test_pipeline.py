import unittest
import numpy as np
from simulate import simulate
from train import evaluate, features

class TestPipeline(unittest.TestCase):
    def test_no_future_features(self):
        self.assertTrue(all(not name.endswith(('_2','_3')) for name in features(1)))
        self.assertNotIn('future_proxy', features(3))
    def test_reproducible(self):
        self.assertTrue(simulate(200, 3).equals(simulate(200, 3)))
    def test_evaluation_and_missing_values(self):
        df=simulate(1000, 4)
        result=evaluate(df,3)
        self.assertGreater(result['n_test_eligible'], result['n_test_scored'])
        self.assertTrue(np.isfinite(result['mae_when_action_events_missing']))
    def test_duplicate_player_rejected(self):
        df=simulate(200, 1); df.loc[1,'player_id']=df.loc[0,'player_id']
        with self.assertRaises(ValueError): evaluate(df,1)
    def test_invalid_moment(self):
        with self.assertRaises(ValueError): features(2)
if __name__=='__main__': unittest.main()
