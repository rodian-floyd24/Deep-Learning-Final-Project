"""Synthetic fixtures for the primary contrast and forecast-row contract."""
import unittest

import pandas as pd
import numpy as np

from joint_score import forecast_check, summarize, ARMS, FAMILIES


class JointComparison(unittest.TestCase):
    def fixture(self):
        data={'id':[4,2,9],'observed':[10.,20.,30.]}
        for family in FAMILIES:
            for arm in ARMS:
                data[family+'_'+arm]=[12.,22.,32.] if arm=='none' else [11.,21.,31.]
        return pd.DataFrame(data)

    def test_gains_and_dollars(self):
        frame=self.fixture()
        forecast_check(frame)
        summary=summarize(frame,'fixture')
        self.assertEqual(len(summary),12)
        both=summary[summary.arm=='24h_72h']
        np.testing.assert_array_equal(both.n,3)
        np.testing.assert_array_equal(both.rmse_gain_vs_no_rain,1.)
        np.testing.assert_array_equal(both.rmse_gain_pct_vs_no_rain,50.)
        np.testing.assert_allclose(both.predicted_to_observed,63./60.)
        frame.loc[:,'hybrid_24h_72h']=[14.,24.,34.]
        row=summarize(frame,'fixture').set_index(['model','arm']).loc['hybrid','24h_72h']
        self.assertEqual(row.rmse_gain_vs_no_rain,-2.)

    def test_invalid_forecasts(self):
        frame=self.fixture();frame.loc[1,'id']=4
        with self.assertRaises(ValueError):forecast_check(frame)
        for bad in [np.inf,0.,-1.,np.nan]:
            frame=self.fixture();frame.loc[2,'gamma_none']=bad
            with self.assertRaises(ValueError):forecast_check(frame)


if __name__=='__main__':
    unittest.main(verbosity=2)
