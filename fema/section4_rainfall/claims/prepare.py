"""Prepare outcome-free features and write the held-out payment vector to a separate directory."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from src.preprocess import occupancy_group

RELEASE=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
PROCESSED=RELEASE/'data/processed'
OUT=HERE/'prepared'
BASE=['id','asOfDate','dateOfLoss','openDate','countyCode','loss_year','coverage_2025','totalBuildingInsuranceCoverage','policyCount','condominiumCoverageTypeCode','eventDesignationNumber','ficoNumber','occupancy_group']
DATE_COLUMNS=['asOfDate','dateOfLoss','openDate']


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def save(p,x):
    tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def array(p,x):
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.save(f,x,allow_pickle=False)
    tmp.replace(p)

def normalize(series):
    return pd.to_datetime(series,format='mixed',errors='coerce',utc=True).dt.tz_localize(None).dt.normalize()

def markers(x):
    z=x.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    return z.mask(z.isin(['','0','nan','None']))

def build_meta(df,split):
    out=df[BASE].copy().reset_index(drop=True)
    date_details={}
    for name in DATE_COLUMNS:
        precise=pd.to_datetime(out[name],format='mixed',errors='coerce',utc=True).dt.tz_localize(None)
        date_details[name+'_nonmidnight']=int((precise.notna() & (precise!=precise.dt.normalize())).sum())
        out[name]=precise.dt.normalize()
    nominal=pd.to_numeric(out.pop('totalBuildingInsuranceCoverage'),errors='coerce')
    out['coverage_nominal']=nominal.where(nominal.ge(0)&np.isfinite(nominal))
    out['countyCode']=out.countyCode.astype('string')
    out['id']=out.id.astype('int64')
    out['split']=split
    asof=out.asOfDate
    out['intake_valid']=out.openDate.notna() & out.dateOfLoss.notna() & out.openDate.ge(out.dateOfLoss) & out.openDate.le(asof)
    if not out.id.is_unique:raise ValueError('Nonunique claim IDs')
    filename=OUT/f'metadata_{split}.parquet'
    tmp=filename.with_suffix('.partial')
    out.to_parquet(tmp,index=False);tmp.replace(filename)
    return dict(rows=len(out),file_sha256=digest(filename),valid_intake_rows=int(out.intake_valid.sum()),missing_open=int(out.openDate.isna().sum()),prior_to_loss=int((out.openDate<out.dateOfLoss).sum()),after_asof=int((out.openDate>asof).sum()),unknown_county=int((~out.countyCode.str.fullmatch('12[0-9]{3}',na=False)).sum()),intake_after_loss_year_end=int((out.openDate.dt.year>out.loss_year).sum()),intake_after_partition_loss_year_end=int((out.openDate.dt.year>dict(train=2018,validation=2020,fresh=2024)[split]).sum()),earliest_open=str(out.openDate.min().date()),latest_open=str(out.openDate.max().date()),all_as_of_dates=[str(v.date()) for v in sorted(asof.dropna().unique())],**date_details)

def prep_dev():
    OUT.mkdir(exist_ok=True,parents=True);audit={}
    for split in ['train','validation']:
        part=pd.read_parquet(PROCESSED/'cohort.parquet',columns=BASE,filters=[('split','=',split)])
        ids=np.load(PROCESSED/f'id_{split}.npy',allow_pickle=False)
        if len(part)!=len(ids) or not part.id.is_unique:raise ValueError('Nonunique development IDs')
        part=part.set_index('id',drop=False).loc[ids].reset_index(drop=True)
        np.testing.assert_array_equal(part.id,ids)
        audit[split]=build_meta(part,split)
    save(OUT/'development_manifest.json',audit)

def load_pages(info):
    chunks=[]
    for item in info:
        p=HERE/item['file']
        if digest(p)!=item['sha256']:raise ValueError('Source page hash mismatch')
        with gzip.open(p,'rt') as stream:records=json.load(stream)['NfipClaims']
        chunks.append(pd.DataFrame.from_records(records))
    return pd.concat(chunks,ignore_index=True)

def prep_fresh():
    OUT.mkdir(exist_ok=True,parents=True)
    release_hashes=dict((line.split('  ',1)[1],line.split('  ',1)[0]) for line in (RELEASE/'SHA256SUMS').read_text().splitlines())
    real_prep=RELEASE/'artifacts/neural_preprocessor.joblib'
    for path in [real_prep,RELEASE/'artifacts/preprocessing_manifest.json',PROCESSED/'cohort.parquet']:
        if digest(path)!=release_hashes[str(path.relative_to(RELEASE))]:raise ValueError('Original release file hash mismatch')
    manifest=json.loads((HERE/'source/manifest.json').read_text())
    info=load_pages(manifest['feature_pages'])
    ids=info.id.to_numpy(dtype='int64')
    if len(ids)!=manifest['positive_n'] or not np.all(np.diff(ids)>0):raise ValueError('Fresh source count or order mismatch')
    if set(info.state)!={'FL'} or set(info.yearOfLoss)!={2024}:raise ValueError('Source filter violation')
    if set(info.asOfDate)!={manifest['as_of']}:raise ValueError('Mixed vintages in response')
    prev=pd.read_parquet(PROCESSED/'cohort.parquet',columns=['id','eventDesignationNumber','ficoNumber'])
    if set(ids)&set(prev.id):raise ValueError('Previously observed ID in fresh loss records')
    loss=normalize(info.dateOfLoss); valid_loss=(loss.notna() & loss.dt.year.eq(2024))
    same_event=pd.Series(False,index=info.index)
    event_coverage={}
    for key in ['eventDesignationNumber','ficoNumber']:
        previous=set(markers(prev[key]).dropna())
        current=markers(info[key])
        shared=current.isin(previous)
        same_event |= shared
        event_coverage[key]={'populated':int(current.notna().sum()),'overlap_records':int(shared.sum()),'overlap_keys':sorted(set(current.loc[shared].dropna()))}
    idx=valid_loss & ~same_event
    retained=info.loc[idx].copy()
    retained['dateOfLoss']=loss.loc[idx]
    retained['loss_year']=retained.dateOfLoss.dt.year
    construction=normalize(retained.originalConstructionDate)
    age=(retained.dateOfLoss-construction).dt.days/365.2425
    retained['building_age']=age.where(age.between(0,200))
    nominal=pd.to_numeric(retained.totalBuildingInsuranceCoverage,errors='coerce')
    cpi_path=PROJECT/'data/raw/cpi_annual.csv'
    cpi=pd.read_csv(cpi_path).set_index('year').cpi
    factor=float(cpi.loc[2025]/cpi.loc[2024])
    retained['coverage_2025']=nominal.where(nominal.ge(0)&np.isfinite(nominal))*factor
    retained['occupancy_group']=retained.occupancyType.map(occupancy_group)
    county=retained.countyCode.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    counties=set(pd.read_csv(PROJECT/'data/raw/florida_counties.csv',dtype=str).countyCode)
    retained['countyCode']=county.mask(county.notna() & ~county.isin(counties),'__UNKNOWN_DOCUMENTATION__')
    retained=retained.sort_values(['dateOfLoss','id']).reset_index(drop=True)
    pre=joblib.load(real_prep)
    xy=pre.transform(retained)
    classic=xy[:,pre.classical_indices].copy()
    if xy.shape!=(len(retained),115) or classic.shape!=(len(retained),108) or not np.isfinite(xy).all(): raise ValueError('Fresh matrix mismatch')
    id_array=retained.id.to_numpy(dtype=np.int64)
    array(OUT/'id_fresh.npy',id_array)
    array(OUT/'X_fresh.npy',np.asarray(xy,dtype='float32'))
    array(OUT/'X_classical_fresh.npy',np.asarray(classic,dtype='float32'))
    fresh=build_meta(retained,'fresh')

    # This block joins positives selected by FEMA and writes their dollar outcome
    # without inspecting distributions, totals, means, quantiles or model forecasts.
    y=load_pages(manifest['withheld_target_pages'])
    np.testing.assert_array_equal(y.id,ids)
    target=pd.to_numeric(y.set_index('id').loc[id_array,'amountPaidOnBuildingClaim'],errors='raise').to_numpy(dtype=np.float64)*factor
    if not np.all(np.isfinite(target)&(target>0)): raise ValueError('FEMA positive target filter mismatch')
    sealed=HERE/'withheld';sealed.mkdir(exist_ok=True)
    array(sealed/'y_fresh.npy',target)
    target_ref={'path':'withheld/y_fresh.npy','id_path':'prepared/id_fresh.npy','sha256':digest(sealed/'y_fresh.npy'),'unit':'2025 USD, loss-year annual-average CPI-U','target':'amountPaidOnBuildingClaim, positive observed building payments','rows':len(id_array)}
    save(OUT/'fresh_manifest.json',dict(source_snapshot=manifest['as_of'],loss_year=2024,all_loss_records=manifest['all_n'],positive_loss_records=manifest['positive_n'],excluded_invalid_loss_date=int((~valid_loss).sum()),embargoed_prior_event=int((valid_loss&same_event).sum()),event_coverage=event_coverage,geographic_source='countyCode, verified Florida county FIPS',metadata=fresh,cpi={'2024':float(cpi.loc[2024]),'2025':float(cpi.loc[2025]),'factor':factor,'source_sha256':digest(cpi_path)},target=target_ref,source_manifest_sha256=digest(HERE/'source/manifest.json'),original_preprocessor_sha256=digest(real_prep),input_sha256={x:digest(OUT/x) for x in ['id_fresh.npy','X_fresh.npy','X_classical_fresh.npy']},completed_utc=datetime.now(timezone.utc).isoformat(),payment_followup='Published extract-as-of observed amounts, not ultimate payments. The 2024 cutoff predates the November 2026 snapshot by at least 22 months for loss dates. No common historical 24-month frozen payout exists.'))
    print('Fresh preprocessing completed for',len(retained),'positive claims; outcomes sealed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('partition',choices=['development','fresh'])
    args=parser.parse_args()
    if args.partition=='development':prep_dev()
    else:prep_fresh()
