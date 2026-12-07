"""Publish source-clock verified, latest-per-storm forecasts for all actual intake cutoffs."""
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from process import afos_records, clock, parse_ranges, HERE, cutoffs, h

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def iso(t):return t.isoformat().replace('+00:00','Z')
def put(path,rows):
    t=path.with_suffix('.partial')
    rows.to_csv(t,index=False)
    t.replace(path)
def release():
    ck=cutoffs()
    afos,errors=afos_records()
    assert not errors,errors[:3]
    ix=pd.read_csv(HERE/'nhc_basin_index.csv').set_index('advisory_id',verify_integrity=True)
    ix.index.name='stem'; ix['index_utc']=pd.to_datetime(ix.index_utc,utc=True)
    a=afos.merge(ix[['index_utc','source_url','index_path']],left_on='stem',right_index=True,how='left',validate='many_to_one')
    a['type']='wmo'
    a['issued_utc']=a[['printed_utc','wmo_utc','index_utc']].max(axis=1)
    # Missing WMO versions block stale older forecasts at the listed NHC issue clock; no height is trusted.
    extras=ix[~ix.index.isin(set(a.stem)) & ix.index_utc.dt.date.isin({(k+timedelta(days=n)).date() for k in ck for n in [-1,0]})].reset_index()
    extras['issued_utc']=extras['index_utc']
    extras['type']='index_only'
    extras['advisory_id']=extras.stem+'_index_only'
    versions=pd.concat([a,extras],ignore_index=True)
    versions['available_utc']=versions.issued_utc+timedelta(hours=1)
    assert versions.advisory_id.is_unique
    latest=[]; docs={}; segs=[]; parts=[]; review=[]
    for cutoff in ck:
        recent=versions[(versions.available_utc<cutoff)&(versions.issued_utc>cutoff-timedelta(hours=24))]
        for sid,g in recent.groupby('storm_id'):
            # Later transmittal wins among bulletins with the same display clock.
            g=g[g.issued_utc==g.issued_utc.max()].sort_values(['wmo_utc','advisory_id'],na_position='first')
            row=g.iloc[-1]; key=row.advisory_id
            if key not in docs:
                pred=[]; official=[]; official_status='unavailable'; local=''; wpath=''; metadata=''
                if row.type=='index_only':
                    status='unverified_missing_wmo'
                elif pd.isna(row.index_utc):
                    status='unverified_missing_nhc_index'
                else:
                    # Check the entire section extract against the independent NHC file. Prefer exact source equality of ranges.
                    html=HERE/f'html/{row.stem}.html.gz'
                    assert html.is_file(),(row.stem,cutoff,'missing official candidate')
                    local=str(html.relative_to(HERE))
                    receipt=json.loads(html.with_suffix('.json').read_text())
                    raw=gzip.decompress(html.read_bytes());assert receipt['sha256']==h(raw)
                    official_text=BeautifulSoup(raw,'html.parser').select_one('pre').get_text().replace('\r','')
                    official,official_status=parse_ranges(official_text)
                    pred,status=parse_ranges(row.raw_text)
                    wpath=f'used/{key}.txt'; (HERE/'used').mkdir(exist_ok=True)
                    normalized=row.raw_text[row.raw_text.index(row.wmo):].strip()
                    assert h(normalized.encode())==row.sha256
                    (HERE/wpath).write_text(normalized)
                    metadata=str(Path(row.query_path).with_suffix('.json'))
                    q=json.loads((HERE/metadata).read_text())
                    assert h(gzip.decompress((HERE/row.query_path).read_bytes()))==q['sha256']
                    if clock(official_text)!=row.printed_utc or abs((row.index_utc-row.printed_utc).total_seconds())>3600 or abs((row.wmo_utc-row.printed_utc).total_seconds())>3600:
                        status='unverified_clock_difference';pred=[]
                    elif pred!=official:
                        status='unverified_content_difference';pred=[]
                    if len(g)>1:
                        if row.type!='wmo' or any(parse_ranges(other.raw_text)[0]!=pred for other in g.itertuples() if other.type=='wmo'):
                            status='unverified_simultaneous_versions';pred=[]
                    # Record potentially meaningful narrative-only predictions for manual review of coverage.
                    m=re.search(r'^STORM\s+SURGE\s*[:.].*?(?=^\s*(?:WIND|RAINFALL|TORNADOES|SURF|NEXT ADVISORY)\s*[:.\n]|\Z)',row.raw_text,re.S|re.M|re.I)
                    if m and not pred and re.search(r'\b\d+\s*(?:to|[-–])\s*\d+\s*(?:feet|ft)\b',' '.join(m.group().split()),re.I):
                        review.append(dict(advisory_id=key,status=status,surge_text=' '.join(m.group().split())))
                if not pred and status=='table_parsed':status='no_qualifying_range'
                if 'unresolved' in status:pred=[]
                source='' if pd.isna(row.source_url) else row.source_url
                data=dict(advisory_id=key,storm_id=sid,source_url=source,issued_utc=iso(row.issued_utc),available_utc=iso(row.available_utc),
                          wmo_utc=iso(row.wmo_utc) if pd.notna(row.wmo_utc) else '',
                          printed_utc=iso(row.printed_utc) if pd.notna(row.printed_utc) else '',
                          index_utc=iso(row.index_utc) if pd.notna(row.index_utc) else '',
                          status=status,range_count=len(pred),nhc_table_status=official_status,
                          sha256='' if pd.isna(row.sha256) else row.sha256,raw_path=wpath,nhc_html_path=local,
                          wmo_query_receipt=metadata)
                docs[key]=data
                for line,lo,hi in pred:
                    segs.append(dict(advisory_id=key,storm_id=sid,issued_utc=data['issued_utc'],segment=line,lower_ft=lo,upper_ft=hi,source_url=source))
            latest.append(dict(cutoff_utc=iso(cutoff),**docs[key]))
    cut_tbl=pd.DataFrame(latest)
    documents=pd.DataFrame(docs.values())
    regions=pd.DataFrame(segs).drop_duplicates()
    assert not cut_tbl.duplicated(['cutoff_utc','storm_id']).any()
    assert documents.advisory_id.is_unique and set(regions.advisory_id)<=set(documents.advisory_id)
    assert regions.lower_ft.ge(0).all() and regions.upper_ft.ge(regions.lower_ft).all()
    for name,frame in [('segments',regions),('advisories',documents),('active_forecasts',cut_tbl),('prose_review',pd.DataFrame(review))]:
        put(HERE/(name+'.csv'),frame)
    logs=versions[versions.available_utc.dt.date.isin({(k+timedelta(days=n)).date() for k in ck for n in [-1,0]})][['advisory_id','storm_id','issued_utc','available_utc','printed_utc','wmo_utc','index_utc','query_path','source_url','type']].copy()
    put(HERE/'all_versions.csv',logs)
    receipt=dict(status='PASS',cutoffs=len(ck),nhc_indexed_basin_advisories=len(ix),afos_bulk_queries=len(list((HERE/'afos').glob('*.gz'))),afos_distinct_versions=len(afos),
                 no_parse_clock_failure=len(errors),active_pairs=len(cut_tbl),distinct_latest=len(documents),latest_with_ranges=documents.status.eq('table_parsed').sum().item(),
                 n_range_rows=len(regions),unique_segment_labels=regions.segment.nunique(),n_cutoffs_with_recent=cut_tbl.cutoff_utc.nunique(),statuses=documents.status.value_counts().to_dict(),
                 context_keys_sha256=sha(HERE.parent/'inputs/context_keys.csv'),rules='Latest available of each indexed Atlantic storm in trailing 24h across all five WMO TCPAT slots. Issued = maximum printed, WMO/DDHHMM, NHC index clock. Available = issued + 1h, strictly before cutoff. Numeric prospective above-ground water height from named forecast rows only; normal tide / observations / narrative-only / unresolved do not trigger.',
                 files={n:sha(HERE/n) for n in ['advisories.csv','segments.csv','active_forecasts.csv','all_versions.csv','nhc_basin_index.csv','prose_review.csv','acquire.py','process.py','release.py']})
    t=HERE/'receipt.partial';t.write_text(json.dumps(receipt,indent=2)+'\n');t.replace(HERE/'receipt.json')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':release()
