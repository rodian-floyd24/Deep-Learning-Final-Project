"""Fault injection for record alignment and development-only model fitting."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from section3 import benchmark_models as bm, data_access as da


class DataBoundaries(unittest.TestCase):
    def setUp(self):
        self.ids=np.array([37,21,85,12],dtype='int64')
        self.y=np.array([4.,2.,16.,8.])
        self.X=np.ones((4,108),dtype='float32')
        self.df=pd.DataFrame({'id':self.ids,'split':'train','dateOfLoss':pd.to_datetime(['2012-01-10']*4),
                              'loss_year':2012,'countyCode':['12001',None,'12013','12015'],
                              'occupancy_group':'residential','target_2025':self.y})
        self.assignment=self.df[['id','split','dateOfLoss']].copy()

    def test_swapped_metadata_duplicate_id_and_target_are_rejected(self):
        for meta,assignment,target in [
                (self.df.iloc[::-1],self.assignment,self.y),
                (self.df,self.assignment.iloc[[0,0,2,3]],self.y),
                (self.df,self.assignment,self.y[::-1])]:
            with self.subTest(), self.assertRaises(ValueError):
                da.checked_part(self.X,target,self.ids,meta,assignment,'train',(4,2000,2018))

    def test_development_loader_requests_only_two_partitions_and_preserves_missing_groups(self):
        calls=[]
        def array_read(path,**kwargs):
            calls.append(path.name)
            split='validation' if '_validation.npy' in path.name else 'train'
            names={f'X_classical_{split}.npy':self.X, f'y_{split}.npy':self.y,
                   f'id_{split}.npy':self.ids+(100 if split=='validation' else 0)}
            return names[path.name]
        def read_table(path,columns,filters):
            split=filters[0][-1]
            self.assertIn(split,['train','validation'])
            self.assertEqual(filters,[('split','=',split)])
            df=self.df.copy()
            if split=='validation':
                df['id']+=100; df['split']=split; df['loss_year']=2020
                df['dateOfLoss']=pd.to_datetime(['2020-01-01']*4)
            return df[columns]
        contracts={'train':(4,2000,2018),'validation':(4,2019,2020)}
        with patch.object(da.np,'load',side_effect=array_read),patch.object(da.pd,'read_parquet',side_effect=read_table),patch.object(da,'SPLITS',contracts):
            dev=da.load_development(Path('.'))
        self.assertEqual(sorted(calls),sorted(f'{p}_{s}.npy' for p in ['id','y','X_classical'] for s in contracts))
        self.assertEqual(dev['validation']['meta'].countyCode.isna().sum(),1)
        self.assertTrue(np.array_equal(dev['validation']['id'],self.ids+100))

    def test_fit_arguments_for_every_family_exclude_validation(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(240,2)); y=np.exp(7+X[:,0]*0.15)
        dev={'train':{'X':X,'y':y,'id':np.arange(len(X))},
             'validation':{'X':np.full((5,2),93.),'y':np.full(5,1e5),'id':np.arange(250,255)}}
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import LinearRegression, Ridge, GammaRegressor
        from sklearn.ensemble import HistGradientBoostingRegressor
        estimators=[DummyRegressor(),LinearRegression(),Ridge(alpha=2.4),GammaRegressor(alpha=0.1,solver='newton-cholesky'),HistGradientBoostingRegressor(max_iter=2,early_stopping=False)]
        spec={'candidates':[],'seed':42,'thread_limit':1,'gamma_retry':{'max_iter':5000},'feature_names':['a','b'],
              'feature_sources':['a','b'],'reference_categories':{},'classical_schema_sha256':'fixture'}
        from contextlib import ExitStack
        seen=[]
        def spy(method,fam):
            def observed(est,features,targets,*a,**kw):
                self.assertTrue(np.array_equal(features,X))
                self.assertTrue(np.array_equal(targets,y / y.mean() if fam=='B3' else y))
                seen.append(fam)
                return method(est,features,targets,*a,**kw)
            return observed
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            for i,est in enumerate(estimators):
                fam='B'+str(i); typ=type(est)
                spec['candidates'].append({'family':fam,'candidate_id':fam,'parameters':est.get_params(),'ridge_lambda':0.01 if i==2 else None})
                stack.enter_context(patch.object(typ,'fit',spy(typ.fit,fam)))
            bm.run_models(dev,spec,Path(td))
        self.assertEqual(seen,list(bm.FAMILIES))
