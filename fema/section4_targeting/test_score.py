import unittest

import pandas as pd

from section4_targeting.score import summarize


class EndpointChecks(unittest.TestCase):
    def test_directions_and_joint_rule(self):
        pairs=pd.DataFrame(dict(observed=[10.,90.],baseline=[12.,70.],adjusted=[10.,85.],old_adjusted=[25.,70.]))
        base,old,new=summarize(pairs,2026,'probe')
        self.assertEqual(base['abs_gap'],18.)
        self.assertFalse(old['joint_pass'])
        self.assertTrue(new['joint_pass'])
        self.assertEqual(new['gap_reduction'],13.)
        self.assertEqual(new['lowered'],1)
        self.assertEqual(new['raised'],1)

    def test_bias_crossing(self):
        pairs=pd.DataFrame(dict(observed=[10.,90.],baseline=[15.,75.],adjusted=[25.,90.],old_adjusted=[15.,75.]))
        new=summarize(pairs,2026,'probe')[-1]
        self.assertEqual(new['shortfall'],-15.)
        self.assertEqual(new['gap_reduction'],-5.)
        self.assertFalse(new['joint_pass'])


if __name__=='__main__':unittest.main()
