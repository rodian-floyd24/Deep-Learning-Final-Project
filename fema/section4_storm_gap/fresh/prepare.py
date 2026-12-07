"""Bind intake features for the later FEMA-named storm independently of payment amounts."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PREP=PROJECT/'section4_targeting/claims/prepared'
ORIG=PROJECT/'section4_targeting/models/run_01'
NHC='https://www.nhc.noaa.gov/archive/2026/al09/al092026.public.013.shtml'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path): return json.loads(path.read_text())


def put(path, data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def main():
    nfile=HERE/'nhc_isaias_advisory_13.html.gz'
    if not nfile.exists():
        r=requests.get(NHC,timeout=(15,50))
        r.raise_for_status()
        nfile.write_bytes(gzip.compress(r.content,mtime=0))
    bulletin=gzip.decompress(nfile.read_bytes())
    assert b'Hurricane Isaias Advisory Number  13' in bulletin and b'AL092026' in bulletin and b'Oct' in bulletin
    registry=read(HERE/'event_inventory.json')
    recent={r['year']:r for r in registry['years']}
    assert recent[2025]['named_rows_total']==0 and recent[2026]['explicit_named_cyclones']=={'Isaias':484}
    assert recent[2026]['source_sha256']==sha(HERE/'events_2026.json.gz')
    rows=pd.DataFrame(json.loads(gzip.decompress((HERE/'events_2026.json.gz').read_bytes()))['NfipClaims'])
    assert rows.id.is_unique and set(rows.columns)==set(recent[2026]['selected_fields'])
    manifest=read(PREP/'fresh_manifest.json')
    issued=read(ORIG/'fresh_receipt.json')
    assert issued['feature_only'] and issued['year']==2026
    assert sha(ORIG/'fresh_predictions.parquet')==issued['predictions_sha256']
    assert issued['feature_manifest_sha256']==sha(PREP/'fresh_manifest.json')
    for name in ['id_fresh.npy','metadata_fresh.parquet','X_fresh.npy','X_classical_fresh.npy']:
        assert sha(PREP/name)==manifest['input_sha256'][name]==issued['feature_files_sha256'][name]
    cols=['id','coverage_nominal','policyCount','intake_valid','dateOfLoss','openDate','asOfDate',
          'opening_followup_days','countyCode','cpi_factor','cpi_contemporaneous_factor']
    m=pd.read_parquet(PREP/'metadata_fresh.parquet',columns=cols)
    assert m.id.is_unique and np.array_equal(m.id,np.load(PREP/'id_fresh.npy',allow_pickle=False))
    assert m.id.isin(rows.id).all()
    base=pd.read_parquet(ORIG/'fresh_predictions.parquet',columns=['id','baseline'])
    assert base.id.is_unique and np.isfinite(base.baseline).all() and (base.baseline>0).all()
    assert set(base.id)==set(m.loc[m.intake_valid,'id'])
    m=m.merge(rows[['id','floodEvent']],on='id',validate='one_to_one').merge(base,on='id',validate='one_to_one')
    m=m.loc[m.floodEvent.eq('2026-10-Isaias-HU') & m.intake_valid].sort_values('id').copy()
    assert len(m)>0
    for key in ('dateOfLoss','openDate','asOfDate'):
        m[key]=pd.to_datetime(m[key]).dt.normalize()
    assert m.openDate.ge(m.dateOfLoss).all() and m.openDate.le(m.asOfDate).all()
    assert (m.asOfDate-m.openDate).dt.days.eq(m.opening_followup_days).all()
    assert m.dateOfLoss.dt.year.eq(2026).all() and m.asOfDate.eq(pd.Timestamp('2026-11-16')).all()
    assert m.countyCode.astype('string').str.fullmatch(r'12\d{3}').all()
    m['storm']='AL092026'
    m['storm_name']='Isaias'
    output=HERE/'features_2026.parquet'
    features=m[['id','baseline','coverage_nominal','policyCount']].reset_index(drop=True)
    features.to_parquet(output,index=False)
    assert pd.read_parquet(output).equals(features)
    diagnostic=HERE/'cohort_2026.parquet'
    m[['id','storm','storm_name','dateOfLoss','openDate','asOfDate','countyCode',
       'opening_followup_days','cpi_factor','cpi_contemporaneous_factor']].to_parquet(diagnostic,index=False)
    descriptor=dict(
        n_claims=len(m), n_storms=m.storm.nunique(), counties=m.countyCode.nunique(),
        min_loss=str(m.dateOfLoss.min().date()),max_loss=str(m.dateOfLoss.max().date()),
        min_open=str(m.openDate.min().date()),max_open=str(m.openDate.max().date()),
        opening_followup_min=int(m.opening_followup_days.min()),opening_followup_median=float(m.opening_followup_days.median()),
        opening_followup_max=int(m.opening_followup_days.max()),opening_followup_180d=int(sum(m.opening_followup_days>=180)))
    receipt={'created_utc':datetime.now(timezone.utc).isoformat(), 'storm':'AL092026','storm_name':'Isaias',
             'fema_label':'2026-10-Isaias-HU','nhc_url':NHC,'nhc_source_sha256':sha(nfile),'event_inventory_sha256':sha(HERE/'event_inventory.json'),
             'raw_data_snapshot':manifest['source_snapshot'], 'cohort':descriptor,'features':features.columns.tolist(),
             'feature_only':True,'features_sha256':sha(output),'cohort_2026_sha256':sha(diagnostic),
             'prior_prediction_receipt_sha256':sha(ORIG/'fresh_receipt.json'),'raw_target_prior_sha256':manifest['target']['sha256'],
             'original_id_sha256':manifest['input_sha256']['id_fresh.npy'],
             'raw_target_ref':str((PREP.parent/manifest['target']['path']).relative_to(PROJECT)),
             'original_id_ref':str((PREP/'id_fresh.npy').relative_to(PROJECT)),
             'amount_units':manifest['target']['unit'],
             'comparison_population':'Every FEMA-attributed Isaias record with a positive observed building payment, a valid opening and a recognized FL county. The tabular adjustment requires no weather match.',
             'maturity':'This is an interim snapshot. It conditions membership on having a positive payment already recorded and leaves possible future payments unfinished.',
             'prior_access':'The earlier targeting study assessed all Florida 2026 positive-payment records. This named-storm subset was not independently untouched by that work.'}
    path=HERE/'feature_receipt.json'
    if path.exists():
        prior=read(path)
        assert {k:v for k,v in prior.items() if k!='created_utc'}=={
            k:v for k,v in receipt.items() if k!='created_utc'}, 'Feature receipt drift'
    else:
        put(path,receipt)
    print(json.dumps(descriptor))


if __name__=='__main__':
    main()
