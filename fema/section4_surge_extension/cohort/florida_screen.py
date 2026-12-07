"""Audit the in-domain storm search using only project release membership and non-payment columns."""
from pathlib import Path
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = PROJECT / 'section4_storm_modalities/claims'
RELEASE = PROJECT / 'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed'
HYBRID = PROJECT / 'section4_rainfall/models/run_01'
COVER = PROJECT / 'section4_storm_surge/inputs/coverage.csv'
RECENT = PROJECT / 'section4_storm_gap/fresh/event_inventory.json'
FEMA = 'https://www.fema.gov/api/open/v3/NfipClaims'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def projected_claims():
    columns = ['id', 'asOfDate', 'dateOfLoss','openDate','floodEvent']
    historical = pd.read_parquet(RELEASE / 'cohort.parquet',columns=columns)
    source = json.loads((SOURCE / 'events_2024_source.json').read_text())
    names = []
    for page in source['pages']:
        path = SOURCE / page['file']
        assert digest(path) == page['sha256']
        with gzip.open(path,'rt') as stream:
            names.extend(json.load(stream)['NfipClaims'])
    names = pd.DataFrame(names)[['id','asOfDate','floodEvent']]
    modern = pd.read_parquet(PROJECT / 'section4_rainfall/claims/prepared/metadata_fresh.parquet',
                             columns=['id','dateOfLoss','openDate','asOfDate'])
    modern = modern.merge(names,on='id',validate='one_to_one',suffixes=('','_event'))
    assert len(modern)==len(names) and pd.to_datetime(modern.asOfDate,utc=True).eq(pd.to_datetime(modern.asOfDate_event,utc=True)).all()
    joined = pd.concat([historical,modern[columns]],ignore_index=True)
    for col in ('dateOfLoss','openDate','asOfDate'):
        joined[col]=pd.to_datetime(joined[col],format='mixed',utc=True, errors='coerce')
    assert joined.id.is_unique and joined.asOfDate.eq(pd.Timestamp('2026-11-16',tz='UTC')).all()
    joined['year']=joined.dateOfLoss.dt.year
    assert joined.year.between(2000,2024).all()
    joined['storm_name']=joined.floodEvent.astype('string').str.strip().str.extract(
        r'^(?:Hurricane|Tropical Storm)\s+([A-Za-z -]+)$', expand=False).str.title()
    return joined


def older_counts():
    base="state eq 'FL' and yearOfLoss lt 2000"
    q=[base, base+" and openDate ne null and floodEvent ne null and amountPaidOnBuildingClaim gt 0"]
    def fetch(query):
        key=hashlib.sha256(query.encode()).hexdigest()[:12]
        path=HERE/f'pre2000_count_{key}.json'
        if not path.exists():
            response=requests.get(FEMA,params={'$filter':query,'$select':'id,openDate,dateOfLoss,asOfDate,floodEvent',
                                               '$top':1,'$inlinecount':'allpages'},timeout=(15,90))
            response.raise_for_status()
            path.write_bytes(response.content)
        body=json.loads(path.read_text());m=body['metadata'];first=body['NfipClaims'][0]
        assert m['filter']==query and first['asOfDate'].startswith('2026-11-16')
        return {'filter':query,'count':m['count'],'url':m['url'],'sha256':digest(path)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(fetch,q))


def main():
    joined=projected_claims()
    freeze=json.loads((HYBRID/'model_freeze.json').read_text())
    for split in ['train','validation']:
        name='common_'+split+'_ids.npy'
        assert digest(HYBRID/name)==freeze['model_and_development_files_sha256'][name]
        ids=np.load(HYBRID/name,allow_pickle=False)
        joined[split]=joined.id.isin(ids)
        assert joined[split].sum()==len(ids)
    matched=joined[joined.storm_name.notna()].copy()
    matched['mature']=(matched.openDate>=matched.dateOfLoss)&(matched.openDate+pd.DateOffset(years=2)<=matched.asOfDate)
    sums=matched.groupby(['year','storm_name'],as_index=False).agg(
        claims=('id','count'), hybrid_train=('train','sum'), hybrid_validation=('validation','sum'),
        valid_24_month_openings=('mature','sum'),first_loss_utc=('dateOfLoss','min'),
        first_opening_utc=('openDate','min'),last_opening_utc=('openDate','max'))
    cover=pd.read_csv(COVER).assign(year=lambda v:v.storm.str[-4:].astype(int))
    sums=sums.merge(cover[['year','storm_name','split','n','triggered']],on=['year','storm_name'],how='left',validate='one_to_one')
    sums['status']='candidate'
    sums.loc[sums.year.lt(2009),'status']='Pre-2009 NHC public-advisory height convention'
    sums.loc[(sums.hybrid_train+sums.hybrid_validation)>0,'status']='Event entered hybrid training or selection'
    sums.loc[sums.split.isin(['train','validation']),'status']='Event entered surge development'
    sums.loc[sums.split.eq('test'),'status']='Event already tested with frozen adjustment'
    assert sums.status.ne('candidate').all()
    recent=json.loads(RECENT.read_text())
    row2026=next(row for row in recent['years'] if row['year']==2026)
    assert set(row2026['explicit_named_cyclones'])=={'Isaias'}
    sums.to_csv(HERE/'florida_storm_inventory.csv',index=False)
    age=older_counts()
    audit={'snapshot':'2026-11-16','population':'positive NFIP Florida building-payment release; compatible named-event labels',
           'asof_maturity_rule':'valid opening date, >=24 calendar months since opening',
           'project_rows_2000_2024':len(joined),'distinct_explicit_named_storms_2000_2024':len(sums),
           'documented_named_storms_passing_all_in_domain_screens':0,
           'status_counts':sums.status.value_counts().to_dict(),
           'pre_2000_metadata_only_counts':age,
           '2026_event_name_counts_all_statuses':row2026['explicit_named_cyclones'],
           'nhc_datum_notice':'https://www.nhc.noaa.gov/news/pns8_2009.shtml',
           'examples':{'Gordon':'https://www.nhc.noaa.gov/archive/2000/pub/PAAL1100.011.html',
                       'Allison':'https://www.nhc.noaa.gov/archive/2001/pub/al012001.public.001.html',
                       'Barry':'https://www.nhc.noaa.gov/archive/2001/pub/al032001.public_a.014.html'},
           'no_candidate_payment_amounts_read':True,'2025_loss_records_read':False,
           'historical_cohort_sha256':digest(RELEASE/'cohort.parquet'),'names_2024_receipt_sha256':digest(SOURCE/'events_2024_source.json'),
           'freeze_sha256':digest(HYBRID/'model_freeze.json'),'prior_coverage_sha256':digest(COVER),'recent_inventory_sha256':digest(RECENT),
           'inventory_sha256':digest(HERE/'florida_storm_inventory.csv')}
    (HERE/'florida_screen.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit['status_counts'],audit['pre_2000_metadata_only_counts'][-1]['count'])


if __name__=='__main__':
    main()
