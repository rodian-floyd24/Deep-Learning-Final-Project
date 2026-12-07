"""Numerical, checkpoint and restricted-loader checks using only synthetic records."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from section4 import neural as n


class NeuralChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n.cpu_setup()

    def test_dollar_metrics_projection(self):
        y = np.array([20., 10., 30.])
        raw = np.array([-4., 13., 27.])
        measured = n.metrics(y, raw)
        self.assertAlmostEqual(measured['rmse'], np.sqrt(418/3))
        self.assertAlmostEqual(measured['mae'], 26/3)
        self.assertAlmostEqual(measured['bias'], -20/3)
        self.assertAlmostEqual(measured['aggregate_ratio'], 40/60)
        self.assertEqual(measured['negative_fraction'], 1/3)
        self.assertAlmostEqual(measured['r2'], 1.-418/200)

    def test_architectures_and_parameter_counts(self):
        grid=n.grid()
        self.assertEqual(len({(tuple(c['hidden']), c['dropout'], c['learning_rate']) for c in grid}),8)
        for candidate,expected in [(grid[0],1281), (grid[-1],9537)]:
            model=n.network(candidate['hidden'],candidate['dropout'])
            self.assertEqual(sum(p.numel() for p in model.parameters()),expected)
            self.assertIsInstance(model[-1], torch.nn.Linear)
            self.assertEqual([type(layer) for layer in model], [torch.nn.Linear, torch.nn.ReLU, torch.nn.Dropout,
                             torch.nn.Linear, torch.nn.ReLU, torch.nn.Dropout, torch.nn.Linear])

    def test_partial_batch_seed_replay_and_tie_patience(self):
        rng=np.random.default_rng(21)
        X=torch.tensor(rng.normal(size=(259,115)),dtype=torch.float32)
        y=np.linspace(1.,925.,259)
        dev={'train':(np.arange(259),X,y),'validation':(np.arange(9),X[:9],y[:9])}
        cfg={'target_scale':float(y.mean()),'adam_betas':[.9,.999],'adam_eps':1e-8,
             'batch_size':256,'n_epochs_max':10,'patience':2}
        with tempfile.TemporaryDirectory() as d:
            dirs=[Path(d)/str(i) for i in range(2)]
            for out in dirs: (out/'checkpoints').mkdir(parents=True)
            # Use zero LR on the fixture only. Epoch ties must keep the very first weights.
            cand=dict(n.grid()[2], learning_rate=0.)
            seen=[]
            forward=torch.nn.Linear.forward
            def spy(layer,z):
                if layer.training and layer.in_features==115:
                    seen.append(len(z))
                return forward(layer,z)
            with patch.object(torch.nn.Linear,'forward',spy):
                a=n.fit_one(dirs[0],dev,cfg,cand,42,'fixture')
            b=n.fit_one(dirs[1],dev,cfg,cand,42,'fixture')
            self.assertEqual(seen,[256,3]*3)
            self.assertEqual(a['stop_reason'],'patience')
            self.assertEqual((a['best_epoch'],a['epochs']),(1,3))
            self.assertEqual(a['best_validation_rmse'], b['best_validation_rmse'])
            model,checkpoint=n.load_checkpoint(dirs[0]/a['model_path'])
            self.assertEqual(checkpoint['epoch'],1)
            raw=n.prediction(model,X[:9],y.mean())
            self.assertEqual(n.metrics(y[:9],raw)['rmse'],a['best_validation_rmse'])
            self.assertFalse(model.training)
            ep=pd.read_csv(dirs[0]/'learning_history.csv')
            self.assertTrue(ep.train_rows.eq(259).all())
            self.assertTrue(ep.epochs_without_improvement.tolist()==[0,1,2])


if __name__=='__main__':
    unittest.main()
