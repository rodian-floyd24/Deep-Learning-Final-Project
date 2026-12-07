import unittest

import numpy as np
import pandas as pd

from section4_large_claims.score import compare, check_prediction


class PortfolioChecks(unittest.TestCase):
    def test_gap_and_rmse_can_move_in_opposite_directions(self):
        rows=pd.DataFrame({'observed':[10.,90.], 'baseline':[10.,70.], 'adjusted':[16.,70.]})
        result=compare(rows)
        self.assertEqual(result['gap_reduction'],6.)
        self.assertGreater(result['rmse_change'],0)
        self.assertFalse(result['joint_pass'])
        rows['adjusted']=[10.,80.]
        self.assertTrue(compare(rows)['joint_pass'])

    def test_overshoot_and_zero_gap(self):
        rows=pd.DataFrame({'observed':[50.,50.], 'baseline':[40.,50.], 'adjusted':[80.,50.]})
        self.assertLess(compare(rows)['gap_reduction'],0)
        self.assertEqual(compare(rows)['adj_shortfall'],-30)
        rows['baseline']=[40.,60.]
        self.assertIsNone(compare(rows)['fraction_gap_removed'])

    def test_prediction_gate_uses_inference_columns(self):
        fr={'threshold_2025usd':100.,'selected_weight':.5,'risk_gate_threshold':.8}
        p=pd.DataFrame(dict(id=[1,2,3], baseline=[80.,120.,130.], tail_probability=[.79,.8,.9],
                excess_mean=[100.,100.,20.], capped_mean=[90.,90.,80.]))
        p['tail_mean']=p.capped_mean+p.excess_mean*p.tail_probability
        p['high_risk']=p.tail_probability>=.8
        p['increment']=np.where(p.high_risk,np.maximum(p.tail_mean-p.baseline,0),0)
        p['adjusted']=p.baseline+.5*p.increment
        check_prediction(p,fr)
        p.loc[0,'adjusted']+=.01
        with self.assertRaises(AssertionError):
            check_prediction(p,fr)


if __name__=='__main__':
    unittest.main()
