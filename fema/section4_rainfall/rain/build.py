"""Build as-of claim-level rainfall from original NWS Climate Report text and feature-only claim metadata."""
from collections import Counter
from datetime import datetime, date, timedelta, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from acquire import HERE,CACHE,SITES,SPAN

MONTHS={m.upper():i for i,m in enumerate(['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']) if i}
TZ={'EST':5,'EDT':4,'CST':6,'CDT':5}
STANDARD={'PNS':6}
ISSUE=re.compile(r'^\s*(\d{1,2}):?(\d{2})\s*([AP]M)\s+(EST|EDT|CST|CDT)\s+(?:MON|TUE|WED|THU|FRI|SAT|SUN)\s+([A-Z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\s*$',re.M)
WMO=re.compile(r'^([A-Z]{4}\d{2})\s+(K[A-Z]{3})\s+(\d{2})(\d{2})(\d{2})(?:\s+([A-Z]{3}))?[ \t]*$',re.M)
VALID=re.compile(r'CLIMATE SUMMARY FOR\s+([A-Z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\s*\.{2,}')
PRECIP=re.compile(r'^\s*PRECIPITATION\s*\(IN(?:CHES)?\)[ \t]*\n\s*YESTERDAY\s+([0-9]*\.[0-9]+|T|MM|M)(?:R)?(?=\s|$)',re.M)
UTC=timezone.utc


def digest_file(p):
    with p.open('rb') as fd:
        return hashlib.file_digest(fd,'sha256').hexdigest()


def read_json(p): return json.loads(p.read_text())


def parse(block,station):
    text=block.decode('ascii','replace').upper().replace('\r','')
    if re.search(r'\b(?:CORRECT(?:ION|ED)?|AMEND(?:ED|MENT)?|RETRANSMISSION|DELAYED|UPDATED)\b',text[:1200]):
        return 'amended_or_delayed'
    if not re.search(r'^CLI'+station+r'[ \t]*$',text,re.M): return 'no_PIL'
    w=WMO.search(text[:240]);v=VALID.search(text[:2200]);msg=ISSUE.search(text[:650])
    if not w or w.group(6) or not v or not msg: return 'ambiguous_or_partial'
    rain=PRECIP.search(text)
    if not rain or rain[1] in ('MM','M'): return 'missing_or_nonfull_total'
    try:
        day=date(int(v[3]),MONTHS[v[1][:3]],int(v[2]))
        td=TZ[msg[4]]
        human=datetime(int(msg[7]),MONTHS[msg[5][:3]],int(msg[6]),int(msg[1])%12+(12 if msg[3]=='PM' else 0),int(msg[2]),tzinfo=UTC)+timedelta(hours=td)
        # WMO header supplies day/time only. Recover the month from the printed issue date and verify agreement.
        wday=int(w[3])
        choices=[(human+timedelta(days=k)).date() for k in range(-1,2) if (human+timedelta(days=k)).day==wday]
        if not choices: return 'inconsistent_issue'
        wstamp=datetime.combine(choices[0],datetime.min.time(),tzinfo=UTC).replace(hour=int(w[4]),minute=int(w[5]))
        if abs((wstamp-human).total_seconds())>2*3600: return 'inconsistent_issue'
        close=datetime.combine(day+timedelta(days=1),datetime.min.time(),tzinfo=UTC)+timedelta(hours=STANDARD.get(station,5))
        if human<close or wstamp<close or max(human,wstamp)>close+timedelta(days=2): return 'outside_full_day'
        observed=0.0 if rain[1]=='T' else float(rain[1])*25.4
        return (station,day,max(human,wstamp),wstamp,human,observed,rain[1]=='T',
                hashlib.sha256(block).hexdigest())
    except (KeyError,ValueError,OverflowError):
        return 'malformed_fields'


def reports():
    entries=[]; allrows=[]; reasons=Counter()
    for station in SITES:
        for start,end in SPAN:
            m=read_json(CACHE/f'{station}_{start}_{end}.json')
            raw=gzip.decompress((CACHE/m['archive']).read_bytes())
            assert hashlib.sha256(raw).hexdigest()==m['sha256']
            entries.append(m)
            for block in raw.split(b'\x03'):
                if len(block)<150: continue
                rec=parse(block,station)
                if isinstance(rec,str): reasons[rec]+=1
                else: allrows.append(rec+(m['archive'],))
    (HERE/'source_manifest.json').write_text(json.dumps(entries,indent=2)+'\n')
    cols=['station','climate_day','issue','wmo_issue','body_issue','mm','trace','bulletin','archive']
    frame=pd.DataFrame(allrows,columns=cols).drop_duplicates(subset=['bulletin'])
    frame['climate_day']=pd.to_datetime(frame.climate_day)
    ordered=frame.sort_values(['station','climate_day','issue','bulletin'])
    first=ordered.groupby(['station','climate_day']).issue.transform('first')==ordered.issue
    first=ordered[first].copy()
    conflict=first.groupby(['station','climate_day']).mm.transform('nunique')>1
    reasons['conflicting_first_editions']=int(conflict.sum())
    first=first[~conflict].drop_duplicates(['station','climate_day'],keep='first')
    first.to_parquet(HERE/'parsed_reports.parquet',index=False)
    assert first[['station','climate_day']].duplicated().sum()==0
    return first,reasons,len(allrows)


def map_counties():
    with ZipFile(HERE/'source/county_centers.zip') as z:
        raw=z.read('counties.txt').decode('latin1').splitlines()
    meta=read_json(HERE/'source/airport_coordinates.json')['features']
    coords={f['id']:f['geometry']['coordinates'] for f in meta}
    coords['PBI']=coords['DJT']
    stations={s:np.radians(coords[s]) for s in SITES}
    setup=[]
    for line in raw:
        if not line.startswith('12 '): continue
        fields=line.split()
        fips='12'+fields[1]
        if fips=='12025': fips='12086'
        lat,lon=[int(x)/1e6 for x in fields[-2:]]
        phi,ell=np.radians([lat,lon])
        def distance(s):
            lng,g=stations[s]
            h=math.sin((phi-g)/2)**2+math.cos(phi)*math.cos(g)*math.sin((ell-lng)/2)**2
            return 2*6371.009*math.asin(min(1,math.sqrt(h)))
        station=min(stations,key=distance)
        setup.append(dict(countyCode=fips,station=station,distance_km=distance(station),
                          county_lat=lat,county_lon=lon,station_lat=coords[station][1],station_lon=coords[station][0]))
    result=pd.DataFrame(setup)
    assert len(result)==67 and result.countyCode.is_unique
    result.to_csv(HERE/'county_stations.csv',index=False)
    return result


def apply(split,daily,mapping):
    meta=HERE.parent/'claims'/'prepared'/f'metadata_{split}.parquet'
    obs=pd.read_parquet(meta,columns=['id','countyCode','openDate','dateOfLoss','intake_valid'])
    assert obs.id.is_unique
    obs['split']=split
    obs=obs.merge(mapping[['countyCode','station','distance_km']],on='countyCode',how='left',validate='many_to_one',sort=False)
    for k in ('openDate','dateOfLoss'): obs[k]=pd.to_datetime(obs[k]).dt.normalize()
    obs['intake_cutoff_utc']=obs.openDate.dt.tz_localize('UTC')
    obs['window_last_day']=pd.concat([obs.dateOfLoss,obs.openDate-pd.Timedelta(days=2)],axis=1).min(axis=1)
    obs['window_end_utc']=(obs.window_last_day+pd.Timedelta(days=1)+pd.to_timedelta(obs.station.map(STANDARD).fillna(5),'h')).dt.tz_localize('UTC')
    cols=['station','climate_day','issue','mm','trace','bulletin']
    for lag in (0,1,2):
        name=f'd{lag}'
        obs['day_key']=obs.window_last_day-pd.Timedelta(days=lag)
        part=daily[cols].rename(columns=dict(climate_day='day_key',issue=f'issue_{name}_utc',mm=f'precip_{name}_mm',trace=f'trace_{name}',bulletin=f'bulletin_{name}'))
        obs=obs.merge(part,how='left',on=['station','day_key'],validate='many_to_one',sort=False)
    obs=obs.drop(columns='day_key')
    ts=[f'issue_d{i}_utc' for i in range(3)]
    obs['latest_issue_utc']=obs[ts].max(axis=1)
    obs['available_by_utc']=obs.latest_issue_utc+pd.Timedelta(hours=1)
    reason=np.select([~obs.intake_valid,obs.openDate.ge({'train':'2019-01-01','validation':'2024-01-01','fresh':'2100-01-01'}[split]),
                     obs.station.isna(),obs.distance_km.gt(100),obs.window_last_day.lt('2000-01-03'),obs[ts].isna().any(axis=1),obs.available_by_utc.ge(obs.intake_cutoff_utc)],
                     ['invalid_intake','opening_after_partition_cutoff','unknown_county','station_beyond_100km','prearchive_window','missing_full_day_report','not_available_by_intake'],default='eligible')
    obs['exclusion_reason']=reason;obs['rain_eligible']=reason=='eligible'
    # Retain report metadata only for issuances that could actually have been used.
    for lag in (0,1,2):
        name=f'd{lag}';issue=f'issue_{name}_utc'
        late=obs[issue].add(pd.Timedelta(hours=1)).ge(obs.intake_cutoff_utc) | obs.intake_cutoff_utc.isna()
        for c in (issue,f'precip_{name}_mm',f'trace_{name}',f'bulletin_{name}'): obs.loc[late,c]=None
    valid=obs.rain_eligible
    obs['rain24_mm']=obs.precip_d0_mm.where(valid)
    obs['rain72_mm']=obs[[f'precip_d{i}_mm' for i in range(3)]].sum(axis=1,min_count=3).where(valid)
    assert valid.any() and obs.loc[valid,ts].notna().all().all()
    assert obs.loc[valid,'available_by_utc'].lt(obs.loc[valid,'intake_cutoff_utc']).all()
    assert obs.loc[valid,'rain72_mm'].ge(obs.loc[valid,'rain24_mm']).all()
    assert obs.rain72_mm.notna().equals(valid) and obs.rain24_mm.notna().equals(valid)
    path=HERE/f'claims_{split}.parquet';obs.to_parquet(path,index=False)
    return dict(path=path.name,sha256=digest_file(path),metadata_sha256=digest_file(meta),records=len(obs),eligible=int(valid.sum()),
                reasons={str(k):int(n) for k,n in obs.exclusion_reason.value_counts().items()},
                climate_day_min=str(obs.loc[valid,'window_last_day'].min()),climate_day_max=str(obs.loc[valid,'window_last_day'].max()))


if __name__=='__main__':
    daily,reasons,n=reports();mapping=map_counties()
    split_files={s:apply(s,daily,mapping) for s in ('train','validation','fresh')}
    result=dict(status='PASS',split_files=split_files,source_manifest_sha256=digest_file(HERE/'source_manifest.json'),
                methodology_sha256=digest_file(HERE/'methodology.json'),parsed_reports_sha256=digest_file(HERE/'parsed_reports.parquet'),
                county_stations_sha256=digest_file(HERE/'county_stations.csv'),source_bulletin_candidates=n,
                usable_station_days=len(daily),parse_rejections=dict(reasons),
                created_utc=datetime.now(UTC).isoformat())
    (HERE/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
