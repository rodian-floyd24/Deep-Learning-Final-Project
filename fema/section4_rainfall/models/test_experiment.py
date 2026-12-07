"""Exercise input alignment, chronological cohort rules, normalization and exact model replay."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from section4_rainfall.models.experiment import (
    cohort_rows, coverage_parameters, fit_adjustment, fit_hybrid, inputs, neural_predict,
    rain_parameters, replace_coverage, base_support, pin_to_training_support, torch, Hybrid)


class RainModelChecks(unittest.TestCase):
    def test_cohort_uses_same_intake_and_rain_rows(self):
        ids=np.array([10,11,12,13],dtype=np.int64)
        meta=pd.DataFrame({'id':ids,'dateOfLoss':pd.to_datetime(['2018-12-01']*4),
                           'openDate':pd.to_datetime(['2018-12-02','2019-01-01','2018-11-30','2018-12-04']),
                           'asOfDate':pd.to_datetime(['2026-11-16']*4),'intake_valid':[True,True,False,True]})
        rain=pd.DataFrame({'id':ids[::-1],'split':'train','rain24_mm':[np.nan,1.,1.,0.],
                           'rain72_mm':[np.nan,2.,1.,0.],'rain_eligible':[False,True,True,True]})
        mask,_,weather,desc=cohort_rows(ids,meta,rain,'train')
        np.testing.assert_array_equal(mask,[True,False,False,False])
        self.assertEqual(weather.id.tolist(),[10])
        self.assertEqual([desc[k] for k in ('excluded_intake_invalid','excluded_intake_after_training_or_development','excluded_weather_after_intake_check')],[1,1,1])
        with self.assertRaises(ValueError):
            cohort_rows(ids,meta,rain.assign(rain72_mm=[np.nan,0.,1.,0.]),'train')

    def test_training_only_rain_and_nominal_transforms(self):
        x=np.zeros((3,115),np.float32)
        c=np.zeros((3,108))
        train={'ids':np.arange(3),'meta':pd.DataFrame({'coverage_nominal':[100.,np.nan,200.]}),'X':x,'classical':c,
               'rain':pd.DataFrame({'rain24_mm':[0.,0.,0.],'rain72_mm':[0.,3.,8.]})}
        rp=rain_parameters(train,['rain24_mm','rain72_mm'])
        cp=coverage_parameters(train)
        replace_coverage(train,cp)
        cx,xx,w=inputs(train,rp)
        self.assertEqual(rp['active'],['rain72_mm'])
        self.assertEqual(xx.shape,(3,117));self.assertEqual(cx.shape,(3,109))
        self.assertTrue((xx[:,-2]==0).all())
        np.testing.assert_allclose(xx[:,-1],w[:,0],atol=1e-6)
        self.assertAlmostEqual(w.mean(),0.)
        np.testing.assert_allclose(train['X'][:,1],train['classical'][:,1])
        np.testing.assert_allclose(xx[:,1],[-np.sqrt(1.5),0.,np.sqrt(1.5)],atol=1e-6)
        valid={'ids':np.arange(2),'meta':pd.DataFrame({'coverage_nominal':[np.nan,1000.]}),
               'X':np.zeros((2,115),np.float32),'classical':np.zeros((2,108))}
        replace_coverage(valid,cp)
        self.assertAlmostEqual(float(valid['X'][0,1]),0.,places=5)
        self.assertGreater(float(valid['X'][1,1]),2)

    def test_unseen_activation_pinned_to_common_training_value(self):
        train={'X':np.zeros((4,115),np.float32),'classical':np.zeros((4,108),np.float64)}
        for a in train.values():
            a[0,0]=1.;a[:,8]=2.
        support=base_support(train)
        self.assertEqual(support['X']['constant_count'],114)
        val={k:np.ones_like(v)*5 for k,v in train.items()}
        pin_to_training_support(val,support)
        for a in val.values():
            self.assertTrue((a[:,0]==5).all())
            self.assertTrue((a[:,1]==0).all())
            self.assertTrue((a[:,8]==2).all())

    def test_exact_gamma_fallback_and_checkpoint_reload(self):
        n=48;nv=16
        rand=np.random.default_rng(43)
        x=rand.normal(size=(n,4)).astype(np.float32);vx=rand.normal(size=(nv,4)).astype(np.float32)
        g=np.linspace(1e4,4e4,n);vg=np.linspace(1.1e4,4.2e4,nv)
        def part(gamma):
            return {'y':gamma.copy(),'meta':pd.DataFrame({'policyCount':1,'coverage_nominal':gamma,
                        'condominiumCoverageTypeCode':'N'},index=range(len(gamma)))}
        train,val=part(g),part(vg)
        simple,p,_=fit_adjustment(train,val,g,vg,x,vx)
        self.assertEqual(simple['weight'],0)
        np.testing.assert_array_equal(p,vg)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint.pt'
            chosen,pred,_=fit_hybrid(train,val,x,vx,g,vg,path,'synthetic fixture')
            self.assertEqual(chosen['selected_update'],0)
            net=Hybrid(chosen['width'])
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            np.testing.assert_array_equal(neural_predict(net,vx,vg),pred)
            np.testing.assert_array_equal(pred,vg)


if __name__=='__main__':
    unittest.main()
