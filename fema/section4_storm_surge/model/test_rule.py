"""Small deterministic guardrail and cohort-weighting checks."""
import unittest
import numpy as np
import pandas as pd

from experiment import apply, fit_full, matched_budget, metrics, triggers


class GateTests(unittest.TestCase):
    def setUp(self):
        self.data=pd.DataFrame(dict(id=list(range(5)),storm=['A','B','B','B','B'],
                 baseline=[100.]*5,surge_ft=[6.,6.,5.999,float('nan'),0.],
                 observed=[200.,50.,80.,44.,11.]))

    def test_complete_storm_weighting(self):
        raw,m=fit_full(self.data)
        self.assertAlmostEqual(raw,1.7)
        self.assertEqual(raw,m)
        flag=triggers(self.data)
        self.assertEqual(list(flag),[True,True,False,False,False])
        b=self.data.baseline.to_numpy()
        state=dict(full_multiplier=m,selected_weight=.5,uniform_training_multiplier=matched_budget(b,flag,m),previous_scalar=1.28)
        p=apply(self.data,state)
        np.testing.assert_allclose(p.full,[170.,170.,100.,100.,100.])
        np.testing.assert_allclose(p.selected,[135.,135.,100.,100.,100.])
        np.testing.assert_allclose(p.uniform_equal_budget,[128.]*5)
        self.assertEqual(metrics(self.data,self.data.observed)['storm_rmse'],0)

    def test_empty_floor_cap(self):
        raw,m=fit_full(self.data.assign(surge_ft=np.nan))
        self.assertIsNone(raw)
        self.assertEqual(m,1)
        self.assertEqual(fit_full(self.data.assign(observed=5.))[1],1)
        self.assertEqual(fit_full(self.data.assign(observed=500.))[1],2)


if __name__=='__main__':
    unittest.main()
