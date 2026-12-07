"""Reconstruct eligibility and deflators directly from feature pages; verify saved arrays without labels."""
import gzip
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def doc(path):
    return json.loads(path.read_text())


def check():
    manifest=doc(HERE/'source/manifest.json')
    fresh=doc(HERE/'prepared/fresh_manifest.json')
    prior=doc(PROJECT/'section4_large_claims/claims/prepared/fresh_manifest.json')
    assert fresh['source_snapshot']==prior['source_snapshot']==manifest['as_of']
    assert fresh['source_manifest_sha256']==sha(HERE/'source/manifest.json')
    assert fresh['cpi_manifest_sha256']==sha(HERE/'source/cpi.json')
    reference=[]
    for e in manifest['feature_pages']:
        path=HERE/e['file']
        assert sha(path)==e['sha256'] and path.resolve().is_relative_to((HERE/'source').resolve())
        rows=json.loads(gzip.decompress(path.read_bytes()))['NfipClaims']
        assert all('amountPaidOnBuildingClaim' not in r for r in rows)
        reference.extend(rows)
    sorted_rows=sorted(reference,key=lambda r:(r['dateOfLoss'],r['id']))
    def day(x):
        return datetime.fromisoformat(x[:-1]).date() if x else None
    valid=[]
    mature=[]
    for row in sorted_rows:
        loss,op,asof=map(day,(row['dateOfLoss'],row['openDate'],row['asOfDate']))
        valid.append(op is not None and loss<=op<=asof)
        mature.append(valid[-1] and (asof-op).days>=180)
    ids=np.array([row['id'] for row in sorted_rows],dtype='<i8')
    assert len(ids)==len(set(ids))==fresh['positive_loss_records']==manifest['positive_n']
    for name,h in fresh['input_sha256'].items():
        assert sha(HERE/'prepared'/name)==h
    meta=pd.read_parquet(HERE/'prepared/metadata_fresh.parquet')
    np.testing.assert_array_equal(ids,meta.id)
    np.testing.assert_array_equal(ids,np.load(HERE/'prepared/id_fresh.npy',allow_pickle=False))
    np.testing.assert_array_equal(valid,meta.intake_valid)
    np.testing.assert_array_equal(mature,meta.opening_followup_180d)
    np.testing.assert_allclose(meta.coverage_nominal,[float(r['totalBuildingInsuranceCoverage']) if r['totalBuildingInsuranceCoverage'] is not None and float(r['totalBuildingInsuranceCoverage'])>=0 else np.nan for r in sorted_rows],equal_nan=True)
    bls=doc(HERE/'source/bls_2025_2026.json')
    official={(int(r['year']),int(r['period'][1:])):float(r['value']) for r in bls['Results']['series'][0]['data'] if r['value']!='-'}
    numerator=official[2025,13]
    cpi=doc(HERE/'source/cpi.json')
    for i,row in enumerate(sorted_rows):
        loss=day(row['dateOfLoss'])
        month=pd.Period(loss,'M')
        previous=month-2
        published=day(cpi['release_calendar'][str(previous)]['released']+'T00:00:00Z')
        assert published<loss.replace(day=1)
        assert meta.cpi_factor.iloc[i]==numerator/official[previous.year,previous.month]
        assert meta.cpi_contemporaneous_factor.iloc[i]==numerator/official[loss.year,min(loss.month,10)]
    eligible_ids=ids[np.array(valid)]
    historical_ids=set()
    earlier=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed/cohort.parquet'
    for p in (earlier,PROJECT/'section4_rainfall/claims/prepared/metadata_fresh.parquet',PROJECT/'section4_large_claims/claims/prepared/metadata_fresh.parquet'):
        historical_ids.update(pd.read_parquet(p,columns=['id']).id)
    assert not historical_ids.intersection(eligible_ids)
    out={'status':'PASS','certified_ids_match':True,'n':len(eligible_ids),'source_all':manifest['all_n'],
         'positive_rows':len(ids),'intake_valid':sum(valid),'opening_followup_180d':sum(mature),
         'ids_sha256':hashlib.sha256(eligible_ids.tobytes()).hexdigest(),'id_array_file_sha256':sha(HERE/'prepared/id_fresh.npy'),
         'metadata_sha256':sha(HERE/'prepared/metadata_fresh.parquet'),'source_manifest_sha256':sha(HERE/'source/manifest.json'),
         'fresh_manifest_sha256':sha(HERE/'prepared/fresh_manifest.json'),'prior_unique_ids_checked':len(historical_ids),
         'no_prior_id_overlap':True,'CPI_checked_every_row_and_release_predates_loss_month':True,
         'annual_base':numerator,'fresh_payments_accessed':False}
    (HERE/'prepared/source_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))

if __name__=='__main__':
    check()
