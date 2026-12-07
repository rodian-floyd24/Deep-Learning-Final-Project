"""Verify outcome-free metadata and fresh feature arrays against the release and raw FEMA rows."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare import BASE,HERE,OUT,PROCESSED,digest,load_pages,save

def verify():
    fresh=json.loads((OUT/'fresh_manifest.json').read_text())
    source=json.loads((HERE/'source/manifest.json').read_text())
    raw=load_pages(source['feature_pages']).set_index('id',verify_integrity=True)
    if len(raw)!=source['positive_n'] or fresh['source_manifest_sha256']!=digest(HERE/'source/manifest.json'):
        raise ValueError('Fresh projection or source manifest mismatch')
    result={}
    dev=json.loads((OUT/'development_manifest.json').read_text())
    names=json.loads((PROCESSED.parents[1]/'artifacts/preprocessing_manifest.json').read_text())
    pos=[names['feature_names'].index(k) for k in names['classical_feature_names']]
    for split in ['train','validation','fresh']:
        file=OUT/f'metadata_{split}.parquet'
        meta=pd.read_parquet(file)
        ids=np.load((OUT if split=='fresh' else PROCESSED)/f'id_{split}.npy',allow_pickle=False)
        np.testing.assert_array_equal(meta.id,ids)
        assert meta.id.is_unique and 'target_2025' not in meta and 'amountPaidOnBuildingClaim' not in meta
        assert set(meta.split)=={split}
        assert meta.openDate.notna().all()
        if split=='fresh':
            assert meta.dateOfLoss.is_monotonic_increasing
            assert np.array_equal(meta.id,meta.sort_values(['dateOfLoss','id']).id)
        assert set(meta.asOfDate.dt.strftime('%Y-%m-%d'))=={'2026-11-16'}
        np.testing.assert_array_equal(meta.intake_valid,meta.openDate.between(meta.dateOfLoss,meta.asOfDate))
        if split=='fresh':
            prior_ids=np.concatenate([np.load(PROCESSED/f'id_{part}.npy',allow_pickle=False) for part in ['train','validation','test']])
            assert not np.isin(ids,prior_ids).any()
            assert meta.loss_year.eq(2024).all()
            joined=raw.loc[ids]
            for field in ['totalBuildingInsuranceCoverage','dateOfLoss','openDate']:
                if field=='totalBuildingInsuranceCoverage':
                    c=pd.to_numeric(joined[field],errors='coerce')
                    np.testing.assert_equal(meta.coverage_nominal.to_numpy(),c.where(c.ge(0)&np.isfinite(c)).to_numpy())
                else:
                    parsed=pd.to_datetime(joined[field],utc=True).dt.tz_localize(None).to_numpy()
                    np.testing.assert_array_equal(meta[field].to_numpy(),parsed)
            assert fresh['metadata']['file_sha256']==digest(file)
            X=np.load(OUT/'X_fresh.npy',mmap_mode='r',allow_pickle=False)
            Xc=np.load(OUT/'X_classical_fresh.npy',mmap_mode='r',allow_pickle=False)
            assert X.shape==(len(ids),115) and Xc.shape==(len(ids),108)
            for start in range(0,len(ids),4096):np.testing.assert_array_equal(X[start:start+4096, pos],Xc[start:start+4096])
        else:
            assert dev[split]['file_sha256']==digest(file)
        result[split]={'rows':len(ids),'valid_intake':int(meta.intake_valid.sum()),'sorted_in_release_or_date_id_order':True,'metadata_sha256':digest(file)}
    save(OUT/'feature_checks.json',{'status':'PASS','partitions':result,'fresh_neural_classical_shared_columns_match':True,'fresh_open_and_loss_dates_match_fema_feature_projection':True,'fresh_nominal_coverage_matches_fema_feature_projection':True,'disjoint_2024_and_prior_positive_cohort_IDs':True,'fresh_outcomes_accessed_by_this_verifier':False})
    print('Verified all metadata and fresh feature representations without opening sealed outcomes.')

if __name__=='__main__':verify()
