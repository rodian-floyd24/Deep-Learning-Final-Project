"""Identify entire named cyclones using claim-level FEMA event labels, without reading targets."""
from pathlib import Path
import gzip
import hashlib
import json
import re

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RELEASE = PROJECT / 'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed'
PREPARED = PROJECT / 'section4_rainfall/claims/prepared'
HURDAT_URL = 'https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def cyclone_ids():
    rows = {}
    with gzip.open(HERE / 'hurdat2.txt.gz', 'rt') as stream:
        for line in stream:
            if re.match(r'^AL[0-9]{6},', line):
                key, name, _ = [value.strip() for value in line.split(',')[:3]]
                pair = (int(key[4:]), name)
                if pair[0] >= 2011 and name not in ('UNNAMED','NOT NAMED'):
                    assert pair not in rows, pair
                    rows[pair] = key
    return rows


def main():
    columns = ['id','split','loss_year','dateOfLoss','openDate','countyCode','asOfDate','floodEvent','ficoNumber','eventDesignationNumber']
    hist = pd.read_parquet(RELEASE / 'cohort.parquet', columns=columns, filters=[('loss_year','>=',2011)])
    meta = pd.read_parquet(PREPARED / 'metadata_fresh.parquet', columns=[c for c in columns if c != 'floodEvent'])
    meta['split'] = 'test'
    source = json.loads((HERE / 'events_2024_source.json').read_text())
    frames = []
    for page in source['pages']:
        path = HERE / page['file']
        assert digest(path) == page['sha256']
        with gzip.open(path,'rt') as f:
            frames.append(pd.DataFrame(json.load(f)['NfipClaims']))
    names = pd.concat(frames,ignore_index=True)
    joined = meta.merge(names[['id','floodEvent','asOfDate']],on='id',validate='one_to_one',suffixes=('','_event'))
    assert len(joined) == len(meta) == len(names)
    assert pd.to_datetime(joined.asOfDate, utc=True).eq(pd.to_datetime(joined.asOfDate_event,utc=True)).all()
    d = pd.concat([hist, joined[columns]],ignore_index=True)
    assert d.id.is_unique and d.loss_year.between(2011,2024).all()
    for col in ['dateOfLoss','openDate','asOfDate']:
        d[col] = pd.to_datetime(d[col],format='mixed',errors='coerce',utc=True).dt.tz_localize(None).dt.normalize()
    assert d.asOfDate.eq(pd.Timestamp('2026-11-16')).all()
    assert d.dateOfLoss.dt.year.eq(d.loss_year).all()
    label = d.floodEvent.astype('string').str.strip()
    name = label.str.extract(r'^(?:Hurricane|Tropical Storm)\s+([A-Za-z -]+)$',expand=False)
    lookup = cyclone_ids()
    d['storm_id'] = [lookup.get((int(year), str(n).upper())) for year,n in zip(d.loss_year,name)]
    assert not (name.notna() & d.storm_id.isna()).any(), list(name[name.notna() & d.storm_id.isna()].unique())
    d['storm_name'] = name.str.title()
    d['county_fips'] = d.countyCode.astype('string')
    counties = set(pd.read_csv(PROJECT / 'section4_rainfall/rain/county_stations.csv', dtype={'countyCode':str}).countyCode)
    assert len(counties) == 67
    good_intake = d.openDate.notna() & d.openDate.ge(d.dateOfLoss) & d.openDate.le(d.asOfDate)
    ontime = ~(d.split.eq('train') & d.openDate.ge('2019-01-01') | d.split.eq('validation') & d.openDate.ge('2021-01-01'))
    good_county = d.county_fips.isin(counties)
    d['eligibility'] = 'eligible'
    d.loc[~good_county,'eligibility'] = 'county unavailable'
    d.loc[~ontime,'eligibility'] = 'opening after development period'
    d.loc[~good_intake,'eligibility'] = 'invalid/missing opening'
    d.loc[d.storm_id.isna(),'eligibility'] = 'FEMA event outside named cyclone definition'
    d.loc[label.isna(),'eligibility'] = 'no FEMA event name'
    d.groupby(['split','loss_year','eligibility']).size().rename('claims').to_csv(HERE / 'cohort_flow.csv')
    audit = d[d.storm_id.notna()].copy()
    audit.groupby(['split','storm_id','storm_name','floodEvent','eventDesignationNumber','ficoNumber','eligibility'],dropna=False).size().rename('claims').to_csv(HERE / 'storm_attribution.csv')
    (d.assign(floodEvent=label.fillna('(missing)')).groupby(['loss_year','floodEvent','eligibility']).size().rename('claims').to_csv(HERE / 'event_labels.csv'))
    e = d.loc[d.eligibility.eq('eligible')].copy()
    e['weather_day'] = e.dateOfLoss.where(e.dateOfLoss < e.openDate,e.openDate - pd.Timedelta(days=1))
    assert e.weather_day.lt(e.openDate).all() and (e.groupby('storm_id').split.nunique() == 1).all()
    e['context_id'] = e.county_fips + '_' + e.weather_day.dt.strftime('%Y%m%d')
    e['anchor_utc'] = e.weather_day.dt.strftime('%Y-%m-%dT18:00:00Z')
    e['intake_cutoff_utc'] = (e.weather_day + pd.Timedelta(days=1)).dt.strftime('%Y-%m-%dT00:00:00Z')
    e.rename(columns={'dateOfLoss':'loss_date','openDate':'open_date','floodEvent':'fema_event'},inplace=True)
    e.sort_values(['loss_date','id'],inplace=True)
    outcols = ['id','split','storm_id','storm_name','fema_event','loss_date','open_date','county_fips','weather_day','anchor_utc','intake_cutoff_utc','context_id']
    (e[outcols].to_parquet(HERE / 'roster.partial',index=False))
    (HERE / 'roster.partial').replace(HERE / 'roster.parquet')
    receipt = {'n_claims':len(e),'n_storms':e.storm_id.nunique(),'n_contexts':e.context_id.nunique(),'n_days':e.weather_day.nunique(),
               'by_split':e.groupby('split').size().to_dict(),'storm_counts':e.groupby('storm_id').size().to_dict(),
               'roster_sha256':digest(HERE / 'roster.parquet'),'historic_release_parquet_sha256':digest(RELEASE / 'cohort.parquet'),
               'fema_2024_acquisition_receipt_sha256':digest(HERE / 'events_2024_source.json'),
               'hurdat2_sha256':digest(HERE / 'hurdat2.txt.gz'),'hurdat2_url':HURDAT_URL}
    write_json(HERE / 'roster_receipt.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
