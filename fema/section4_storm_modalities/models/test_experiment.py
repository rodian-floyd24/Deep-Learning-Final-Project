"""Small regression tests for storm weighting, context reduction, prediction and scoring separation."""
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from section4_storm_modalities.models import experiment as m


def fixture():
    rng=np.random.default_rng(17)
    storm=np.array(['A','A','A','A','B','V','V','W'])
    ci=np.array([0,0,1,1,1,2,2,3])
    radar=rng.random((4,2,8,8),dtype=np.float32)
    radar[:,1]=(radar[:,1]>.3)
    radar[:,0]*=radar[:,1]
    tokens=np.array([[2,3,0],[2,0,0],[4,3,0],[5,4,0]])
    return dict(id=np.arange(8),baseline=np.array([25.,25.,15.,59.,75.,84.,17.,51.]),storm=storm,context_index=ci,
                split=np.array(['train']*5+['validation']*3),context_ids=np.array(['k1','k2','k3','k4']),
                radar=radar,tokens=tokens,attention_mask=tokens!=0,y=np.array([40.,81.,22.,98.,23.,112.,23.,176.]))


class StormTests(unittest.TestCase):
    def test_metrics(self):
        y=np.array([0.,0.,0.,0.]);p=np.array([2.,2.,2.,8.])
        check=m.metrics(y,p,np.array(['A','A','A','B']))
        self.assertAlmostEqual(check['claim_rmse'],np.sqrt(19))
        self.assertAlmostEqual(check['storm_rmse'],np.sqrt(34))
        self.assertEqual(check['mean_per_storm_rmse'],5.)

    def test_fixture_end_to_end(self):
        a=fixture();tr=a['split']=='train'
        weights=m.weights_by_storm(a['storm'][tr])
        self.assertEqual(sum(weights[:-1]),.5)
        self.assertEqual(weights[-1],.5)
        n,seen=m.seen_tokens(a,tr)
        self.assertEqual(n,4)
        self.assertFalse(4 in seen)
        _, t, _=m.tensors(a,seen)
        self.assertEqual(int(t[2,0]),1)
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            for p in ['features','development']:
                b=a.copy()
                if p=='features':
                    b['id']=b['id']+100;b['storm']=np.repeat('T',len(b['id']));b['split']=np.repeat('test',len(b['id']))
                    b.pop('y')
                np.savez(dest/(p+'.npz'),**b)
            vocab=dest/'vocabulary.json';vocab.write_text(json.dumps({'<PAD>':0,'<UNK>':1,'foo':2,'bar':3,'baz':4,'quux':5}))
            args=Namespace(development=dest/'development.npz',features=dest/'features.npz',vocabulary=vocab,run=dest/'run')
            m.fit_run(args);m.replay(args);m.issue(args)
            self.assertEqual(m.read(args.run/'heldout_receipt.json')['n_claims'],8)
            with self.assertRaises(ValueError):m.load_npz(args.development,True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    unittest.main()
