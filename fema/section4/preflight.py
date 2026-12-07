"""Validate the frozen inputs and replay the two benchmarks on validation only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from section3.release_contract import sha,write_json,ARCHIVE_SHA
from section3.data_access import read_partition
from section3.benchmark_models import scores,project

def read(p):
    return json.loads(Path(p).read_text())

def verify(root,bench,out):
    f=read(bench/'benchmark_freeze.json'); cfg=read(bench/'benchmark_config.json')
    archive=Path(cfg['archive_path']); receipt=Path(cfg['receipt_path'])
    assert sha(archive)==f['release_sha256']==ARCHIVE_SHA
    assert sha(receipt)==cfg['receipt_sha256']
    assert sha(root/'SHA256SUMS')==read(receipt)['payload_manifest_sha256']
    assert sha(Path(cfg['section2_path']))==f['section2_sha256']
    inventory=read(bench/'verification/run_files_sha256.json')
    for rel,h in inventory.items():
        if sha(bench/rel)!=h: raise ValueError('Section 3 inventory mismatch: '+rel)
    implementation=read(bench/'verification/implementation_sha256.json')
    for name,h in implementation.items():
        assert sha(Path(__file__).resolve().parents[1]/'section3'/name)==h, name
    manifest=read(root/'artifacts/preprocessing_manifest.json')
    sums={path:digest for digest,path in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
    for p in ['artifacts/preprocessing_manifest.json','tables/classical_output_schema.csv','tables/output_schema.csv','data/processed/cohort.parquet','data/processed/split_assignments.parquet']+[f'data/processed/{kind}_{s}.npy' for s in ['train','validation'] for kind in ['X','X_classical','id','y']]:
        assert sha(root/p)==sums[p],p
    assert manifest['target_unit']=='2025 USD'
    assert len(manifest['feature_names'])==115 and len(manifest['classical_feature_names'])==108
    assert manifest['feature_names']==f['ordered_neural_features'] and manifest['classical_feature_names']==f['ordered_classical_features']
    assert f['overall_candidate_id']=='B3-04' and f['models']['B3']['parameters']['alpha']==1 and f['named_baseline_candidate_id']=='B1-ols'
    validation=read_partition(root,'validation')
    full=pd.read_parquet(bench/'predictions/validation.parquet')
    comp=pd.read_csv(bench/'results/family_comparison.csv',float_precision='round_trip').set_index('family')
    paired=validation['meta'][['id','split','loss_year','occupancy_group']].copy()
    paired['observed']=validation['y']; metrics={}
    for split in ('train','validation'):
        X=np.load(root/f'data/processed/X_{split}.npy',mmap_mode='r')
        small=np.load(root/f'data/processed/X_classical_{split}.npy',mmap_mode='r')
        indices=[manifest['feature_names'].index(k) for k in manifest['classical_feature_names']]
        assert X.shape==((98832 if split=='train' else 7805),115) and np.isfinite(X).all()
        for start in range(0,len(X),4096):
            assert np.array_equal(X[start:start+4096][:,indices],small[start:start+4096])
    for family,name,expected in [('B1','OLS',(75871.66,53688.33)),('B3','Gamma',(66510.45,42947.68))]:
        info=f['models'][family]; assert sha(bench/info['path'])==info['sha256']
        model=joblib.load(bench/info['path'])
        raw=model.predict_raw(validation['X']);pred=project(raw)
        prev=full[full.family==family]; assert np.array_equal(prev.id,paired.id) and np.array_equal(prev.observed,paired.observed)
        np.testing.assert_allclose(raw,prev.raw_prediction,rtol=1e-10,atol=1e-6)
        np.testing.assert_allclose(pred,prev.prediction,rtol=1e-10,atol=1e-6)
        metrics[name]=scores(validation['y'],pred)
        assert tuple(round(metrics[name][k],2) for k in ('rmse','mae'))==expected
        np.testing.assert_allclose([metrics[name]['rmse'],metrics[name]['mae']],comp.loc[family,['validation_rmse','validation_mae']].to_numpy(float))
        paired[name+'_raw']=raw;paired[name]=pred
    paired.to_parquet(out/'validation_benchmarks.parquet',index=False)
    write_json(out/'preflight.json',{'status':'PASS','benchmark_freeze_sha256':sha(bench/'benchmark_freeze.json'),'release_sha256':sha(archive),'receipt_sha256':sha(receipt),'section2_sha256':f['section2_sha256'],'schema_hashes':f['schema_hashes'],'benchmark_validation_replay':metrics,'section3_delivery':read(bench/'verification/delivery_checks.json'),'development_partitions':['train','validation'],'release_root':str(root),'benchmark_run':str(bench),'benchmark_inventory_files_verified':len(inventory)})
