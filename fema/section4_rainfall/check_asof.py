"""Independently check the as-issued weather assigned to every included claim before unblinding payments."""
import hashlib
import json
import re
import gzip
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RAIN=HERE/'rain'
OUT=HERE/'audit'


def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(path.read_text())


def check():
    OUT.mkdir(exist_ok=True)
    receipt=read(RAIN/'receipt.json')
    daily=pd.read_parquet(RAIN/'parsed_reports.parquet')
    assert receipt['status']=='PASS' and sha(RAIN/'parsed_reports.parquet')==receipt['parsed_reports_sha256']
    manifest=read(RAIN/'source_manifest.json')
    assert sha(RAIN/'source_manifest.json')==receipt['source_manifest_sha256']
    archived={k['archive']:k for k in manifest}
    mapping=pd.read_csv(RAIN/'county_stations.csv',dtype={'countyCode':str}).set_index('countyCode')
    assert sha(RAIN/'county_stations.csv')==receipt['county_stations_sha256'] and len(mapping)==67
    assert not daily.duplicated(['station','climate_day']).any() and daily.bulletin.is_unique
    rowby=daily.set_index('bulletin')
    coverage=[];reasons=[];months=[];ids=[];used=set()
    for split in ('train','validation','fresh'):
        path=RAIN/f'claims_{split}.parquet'
        assert sha(path)==receipt['split_files'][split]['sha256']
        meta=HERE/'claims/prepared'/f'metadata_{split}.parquet'
        assert sha(meta)==receipt['split_files'][split]['metadata_sha256']
        source=pd.read_parquet(meta,columns=['id','dateOfLoss','openDate','countyCode','intake_valid'])
        weather=pd.read_parquet(path)
        assert len(source)==len(weather) and source.id.is_unique and weather.id.is_unique and weather.split.eq(split).all()
        np.testing.assert_array_equal(weather.id,source.id)
        assert weather.rain_eligible.dtype==bool and weather.exclusion_reason.eq('eligible').equals(weather.rain_eligible)
        np.testing.assert_array_equal(weather.rain_eligible,weather.rain24_mm.notna() & weather.rain72_mm.notna())
        picked=weather[weather.rain_eligible].copy();s=source[weather.rain_eligible]
        assert len(picked) and s.intake_valid.all() and (s.openDate>=s.dateOfLoss).all()
        if split!='fresh':
            assert s.openDate.lt('2019-01-01' if split=='train' else '2024-01-01').all()
        ids.append(set(s.id))
        # Match full calendar days near loss and opening, with no knowledge of opening time.
        expected=s.dateOfLoss.where(s.dateOfLoss<=s.openDate-pd.Timedelta(days=2),s.openDate-pd.Timedelta(days=2))
        np.testing.assert_array_equal(expected,picked.window_last_day)
        cut=pd.to_datetime(s.openDate,utc=True)
        assert (cut==picked.intake_cutoff_utc).all()
        np.testing.assert_array_equal(s.countyCode.map(mapping.station),picked.station)
        np.testing.assert_allclose(s.countyCode.map(mapping.distance_km),picked.distance_km,atol=1e-8,rtol=0)
        assert (picked.distance_km<=100).all()
        close=pd.to_datetime(expected,utc=True)+pd.Timedelta(days=1)+pd.to_timedelta(np.where(picked.station=='PNS',6,5),unit='h')
        assert (close==picked.window_end_utc).all()
        for lag in range(3):
            refs=picked[f'bulletin_d{lag}'];used.update(refs)
            ix=rowby.loc[refs].reset_index(drop=True)
            np.testing.assert_array_equal(ix.station,picked.station)
            np.testing.assert_array_equal(ix.climate_day,expected-pd.Timedelta(days=lag))
            np.testing.assert_allclose(ix.mm,picked[f'precip_d{lag}_mm'],rtol=0,atol=0)
            issue=picked[f'issue_d{lag}_utc']
            np.testing.assert_array_equal(ix.issue,issue)
            assert ((issue+pd.Timedelta(hours=1))<cut).all() and (issue>=close-pd.Timedelta(days=lag)).all()
            trace=ix.trace.to_numpy(dtype=bool)
            assert (ix.mm.to_numpy()[trace]==0.).all()
        timemax=picked[[f'issue_d{i}_utc' for i in range(3)]].max(axis=1)
        assert (timemax==picked.latest_issue_utc).all() and (picked.available_by_utc==timemax+pd.Timedelta(hours=1)).all()
        np.testing.assert_allclose(picked.rain24_mm,picked.precip_d0_mm,rtol=0,atol=0)
        np.testing.assert_allclose(picked.rain72_mm,picked[[f'precip_d{i}_mm' for i in range(3)]].sum(axis=1),rtol=0,atol=1e-9)
        assert picked.rain24_mm.ge(0).all() and picked.rain72_mm.ge(picked.rain24_mm-1e-9).all()
        lead=(cut-picked.available_by_utc).dt.total_seconds()/3600
        gap=(s.dateOfLoss-expected).dt.days
        coverage.append(dict(split=split,positive_records=len(weather),matched_records=len(picked),matched_fraction=len(picked)/len(weather),
             covered_counties=picked.countyCode.nunique(),stations=picked.station.nunique(),original_claim_losses_on_last_rain_day=int((gap==0).sum()),
             original_claim_losses_after_last_rain_day=int((gap>0).sum()),min_publication_buffer_beyond_one_hour=float(lead.min()),
             median_station_distance_km=float(picked.distance_km.median()),p90_station_distance_km=float(picked.distance_km.quantile(.9)),
             p50_24h_mm=picked.rain24_mm.median(),p90_24h_mm=picked.rain24_mm.quantile(.9),p50_72h_mm=picked.rain72_mm.median(),p90_72h_mm=picked.rain72_mm.quantile(.9)))
        reasons.extend(dict(split=split,reason=k,n=int(v)) for k,v in weather.exclusion_reason.value_counts().items())
        tab=weather.groupby(weather.dateOfLoss.dt.to_period('M').astype(str)).rain_eligible.agg(['size','sum'])
        months.extend(dict(split=split,loss_month=k,positive_records=int(r['size']),matched_records=int(r['sum'])) for k,r in tab.iterrows())
    assert not(ids[0]&ids[1] or ids[1]&ids[2] or ids[0]&ids[2])
    # Read each contributing archive once. For a reproducible sample from every station-era file,
    # independently recover the actual reported inches from the text whose bytes were hashed.
    dist=rowby.loc[sorted(used)].sort_values('climate_day')
    samples=pd.concat([frame.iloc[sorted(set((0,len(frame)//2,len(frame)-1)))] for _,frame in dist.groupby('archive')])
    amount_re=re.compile(rb'PRECIPITATION\s*\(IN(?:CHES)?\)\s*\n\s*YESTERDAY\s+([\d.]+|T)(?:R)?\s',re.I)
    count=0
    for archive,group in samples.groupby('archive'):
        raw=gzip.decompress((RAIN/'source/bulletins'/archive).read_bytes())
        assert hashlib.sha256(raw).hexdigest()==archived[archive]['sha256']
        wanted=set(group.index)
        for block in raw.split(b'\x03'):
            h=hashlib.sha256(block).hexdigest()
            if h not in wanted:continue
            match=amount_re.search(block.replace(b'\r',b''));assert match,(archive,h)
            mm=0 if match[1].upper()==b'T' else float(match[1])*25.4
            assert abs(mm-group.loc[h,'mm'])<1e-9
            wanted.remove(h);count+=1
        assert not wanted,(archive,wanted)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    pd.DataFrame(reasons).to_csv(OUT/'exclusions.csv',index=False)
    pd.DataFrame(months).to_csv(OUT/'coverage_month.csv',index=False)
    result=dict(status='PASS',audited_utc=datetime.now(timezone.utc).isoformat(),rain_receipt_sha256=sha(RAIN/'receipt.json'),
                rows_verified=sum(r['matched_records'] for r in coverage),distinct_bulletins=len(used),
                contributing_source_archives=int(dist.archive.nunique()),raw_bulletins_independently_parsed=count,
                coverage_files_sha256={x:sha(OUT/x) for x in ['coverage.csv','exclusions.csv','coverage_month.csv']})
    receipt_path=OUT/'asof.json'
    if receipt_path.exists():
        prior=read(receipt_path)
        result['audited_utc']=prior['audited_utc']
        if prior!=result:
            raise ValueError('The existing issuance audit belongs to different inputs or results')
    else:
        receipt_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    check()
