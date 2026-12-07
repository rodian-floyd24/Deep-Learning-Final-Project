"""Prepare 2026 predictors and mechanically seal the ID-aligned as-of positive payment vector."""
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from section4_rainfall.claims.prepare import array, digest, markers, normalize, save, RELEASE, PROCESSED
from section4_large_claims.claims.prepare import date_span, META_COLUMNS as HISTORICAL_COLUMNS
from section4_targeting.claims.cpi import run as prepare_cpi
from src.preprocess import occupancy_group

OUT=HERE/'prepared'
SOURCE=HERE/'source/manifest.json'
YEAR=2026


def load_pages(entries):
    frames=[]
    for entry in entries:
        path=HERE/entry['file']
        assert digest(path)==entry['sha256'], path
        with gzip.open(path,'rt') as f:
            rows=json.load(f)['NfipClaims']
        assert len(rows)==entry['count'] and rows[0]['id']==entry['first_id'] and rows[-1]['id']==entry['last_id']
        frames.append(pd.DataFrame.from_records(rows))
    ordered=pd.concat(frames,ignore_index=True)
    assert ordered.id.is_unique and ordered.id.is_monotonic_increasing
    return ordered


def prior_ids_and_events():
    cols=['id','eventDesignationNumber','ficoNumber']
    paths=[PROCESSED/'cohort.parquet',PROJECT/'section4_rainfall/claims/prepared/metadata_fresh.parquet',
           PROJECT/'section4_large_claims/claims/prepared/metadata_fresh.parquet']
    return pd.concat([pd.read_parquet(p,columns=cols) for p in paths], ignore_index=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(SOURCE.read_text())
    original=json.loads((PROJECT/'section4_rainfall/claims/source/manifest.json').read_text())
    assert manifest['signature']==original['signature'] and manifest['as_of']==original['as_of']
    release_files={r.split('  ',1)[1]:r.split('  ',1)[0] for r in (RELEASE/'SHA256SUMS').read_text().splitlines()}
    prep_path=RELEASE/'artifacts/neural_preprocessor.joblib'
    for path in (prep_path,RELEASE/'artifacts/preprocessing_manifest.json',PROCESSED/'cohort.parquet'):
        assert release_files[str(path.relative_to(RELEASE))]==digest(path)
    data=load_pages(manifest['feature_pages'])
    assert len(data)==manifest['positive_n'] and set(data.state)=={'FL'} and set(data.yearOfLoss)=={YEAR}
    assert set(data.asOfDate)=={manifest['as_of']}
    source_ids=data.id.to_numpy(dtype=np.int64).copy()
    prior=prior_ids_and_events()
    assert prior.id.is_unique and not data.id.isin(prior.id).any()
    overlap={}
    data['prior_event_overlap']=False
    for key in ('eventDesignationNumber','ficoNumber'):
        current=markers(data[key])
        shared=current.isin(markers(prior[key]).dropna())
        data['prior_event_overlap'] |= shared
        overlap[key]={'populated':int(current.notna().sum()),'overlap_records':int(shared.sum()),
                      'overlap_keys':sorted(set(current[shared].dropna()))}
    for key in ('asOfDate','dateOfLoss','openDate'):
        parsed=pd.to_datetime(data[key],format='mixed',errors='raise',utc=True).dt.tz_localize(None)
        assert parsed.dropna().eq(parsed.dropna().dt.normalize()).all()
        data[key]=parsed
    assert data.dateOfLoss.dt.year.eq(YEAR).all() and data.dateOfLoss.le(data.asOfDate).all()
    data['loss_year']=YEAR
    data['split']='fresh'
    data['intake_valid']=data.openDate.between(data.dateOfLoss,data.asOfDate)
    data['opening_followup_days']=(data.asOfDate-data.openDate).dt.days
    data['opening_followup_180d']=data.intake_valid & data.opening_followup_days.ge(180)
    age=(data.dateOfLoss-normalize(data.originalConstructionDate)).dt.days / 365.2425
    data['building_age']=age.where(age.between(0,200))
    nominal=pd.to_numeric(data.totalBuildingInsuranceCoverage,errors='coerce')
    data['coverage_nominal']=nominal.where(nominal.ge(0)&np.isfinite(nominal))
    data['occupancy_group']=data.occupancyType.map(occupancy_group)
    valid_counties=set(pd.read_csv(PROJECT/'data/raw/florida_counties.csv',dtype=str).countyCode)
    c=data.countyCode.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    data['countyCode']=c.mask(c.notna() & ~c.isin(valid_counties),'__UNKNOWN_DOCUMENTATION__')
    cpi=prepare_cpi()
    months=data.dateOfLoss.dt.strftime('%Y-%m')
    data['cpi_factor']=months.map({k:v['factor'] for k,v in cpi['months'].items()})
    data['cpi_contemporaneous_factor']=months.map({k:v['secondary_factor'] for k,v in cpi['months'].items()})
    assert data[['cpi_factor','cpi_contemporaneous_factor']].gt(0).all().all()
    data['coverage_2025']=data.coverage_nominal*data.cpi_factor
    data=data.sort_values(['dateOfLoss','id']).reset_index(drop=True)
    ids=data.id.to_numpy(dtype=np.int64)
    processor=joblib.load(prep_path)
    neural=np.asarray(processor.transform(data),dtype=np.float32)
    classical=neural[:,processor.classical_indices].copy()
    assert neural.shape==(len(ids),115) and classical.shape==(len(ids),108) and np.isfinite(neural).all()
    array(OUT/'id_fresh.npy',ids)
    array(OUT/'X_fresh.npy',neural)
    array(OUT/'X_classical_fresh.npy',classical)
    meta_path=OUT/'metadata_fresh.parquet'
    extra=['opening_followup_days','opening_followup_180d','cpi_factor','cpi_contemporaneous_factor']
    data[HISTORICAL_COLUMNS+extra].to_parquet(meta_path.with_suffix('.partial'),index=False)
    meta_path.with_suffix('.partial').replace(meta_path)
    meta=pd.read_parquet(meta_path)
    np.testing.assert_array_equal(meta.id,np.load(OUT/'id_fresh.npy',allow_pickle=False))
    names=json.loads((RELEASE/'artifacts/preprocessing_manifest.json').read_text())
    classical_ix=[names['feature_names'].index(x) for x in names['classical_feature_names']]
    np.testing.assert_array_equal(np.load(OUT/'X_fresh.npy',allow_pickle=False)[:,classical_ix],
                                  np.load(OUT/'X_classical_fresh.npy',allow_pickle=False))
    m=meta[meta.intake_valid]
    days=m.dateOfLoss.dt.strftime('%Y-%m-%d').value_counts()
    most=sorted(days[days==days.max()].index)[0]
    report=dict(rows=len(meta),file_sha256=digest(meta_path),valid_intake_rows=len(m),
                missing_open=int(meta.openDate.isna().sum()),prior_to_loss=int((meta.openDate<meta.dateOfLoss).sum()),
                after_asof=int((meta.openDate>meta.asOfDate).sum()),unknown_county=int((~meta.countyCode.isin(valid_counties)).sum()),
                prior_ids_checked=prior.id.nunique(),positive_prior_event_overlap=int(meta.prior_event_overlap.sum()),
                earliest_open=str(m.openDate.min().date()),latest_open=str(m.openDate.max().date()),
                earliest_loss=str(m.dateOfLoss.min().date()),latest_loss=str(m.dateOfLoss.max().date()),
                loss_to_snapshot=date_span((m.asOfDate-m.dateOfLoss).dt.days),
                opening_to_snapshot=date_span(m.opening_followup_days),loss_to_opening=date_span((m.openDate-m.dateOfLoss).dt.days),
                opening_followup_at_least_180d=int(m.opening_followup_180d.sum()),unique_loss_dates=len(days),
                modal_loss_date=most,modal_loss_date_claims=int(days[most]),intake_valid_counties=m.countyCode.nunique(),
                intake_valid_loss_month_counts={str(k):int(v) for k,v in m.dateOfLoss.dt.month.value_counts().sort_index().items()},
                intake_valid_events={str(k):int(v) for k,v in markers(m.eventDesignationNumber).fillna('Unassigned').value_counts().items()})
    hashes={n:digest(OUT/n) for n in ['id_fresh.npy','X_fresh.npy','X_classical_fresh.npy','metadata_fresh.parquet']}
    save(OUT/'feature_checks.json',dict(status='PASS',metadata=report,input_sha256=hashes,
         reference_encoder=digest(prep_path),disjoint_from_all_2000_2025_positive_ids=True,
         finite_115_and_classical_projection_108=True,loss_year_2026_only=True,alignment='dateOfLoss then ID',
         outcomes_accessed_for_feature_checks=False))
    # Only the sealing step receives the raw payment projection.
    labels=load_pages(manifest['withheld_target_pages'])
    np.testing.assert_array_equal(labels.id,source_ids)
    nominal_paid=labels.set_index('id',verify_integrity=True).loc[ids,'amountPaidOnBuildingClaim'].to_numpy(dtype=np.float64)
    adjusted=nominal_paid*meta.cpi_factor.to_numpy()
    assert np.isfinite(adjusted).all() and np.all(adjusted>0.)
    target_path=HERE/'withheld/y_fresh.npy'
    array(target_path,adjusted)
    target=dict(path='withheld/y_fresh.npy',id_path='prepared/id_fresh.npy',sha256=digest(target_path),rows=len(meta),
                unit='Approximate 2025 USD using prior published two-month-lag CPI-U',target='Positive amountPaidOnBuildingClaim')
    save(OUT/'fresh_manifest.json',dict(source_snapshot=manifest['as_of'],loss_year=YEAR,
         all_loss_records=manifest['all_n'],positive_loss_records=manifest['positive_n'],excluded_invalid_loss_date=0,
         event_coverage=overlap,metadata=report,target=target,cpi=cpi,input_sha256=hashes,
         source_manifest_sha256=digest(SOURCE),calendar_inventory_sha256=digest(HERE/'source/calendar_inventory.json'),
         cpi_manifest_sha256=digest(HERE/'source/cpi.json'),original_preprocessor_sha256=digest(prep_path),
         completed_utc=datetime.now(timezone.utc).isoformat(),
         payment_followup='Interim observed positive amounts with unequal, often short follow-up. The 180-day opening subset is predefined.'))
    print('2026 feature identity verified and positive payment vector sealed:',json.dumps(report))

if __name__=='__main__':
    main()
