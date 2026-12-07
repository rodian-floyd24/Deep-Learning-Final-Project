"""Select the active public bulletins by time alone, then attach local surge ranges by county."""
from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from prepare_keys import ROOT, OUT, collect, sha

ARCH=ROOT/'archive'
GEO=ROOT/'geography'

def load_advisories():
    a=pd.read_csv(ARCH/'advisories.csv',dtype={'advisory_id':str,'storm_id':str})
    assert a.advisory_id.notna().all() and a.advisory_id.is_unique and a.storm_id.notna().all()
    a['issue']=pd.to_datetime(a.issued_utc,format='mixed',utc=True)
    a['available']=pd.to_datetime(a.available_utc,format='mixed',utc=True)
    assert a.issue.notna().all() and a.available.ge(a.issue+pd.Timedelta(hours=1)).all()
    return a

def select_active(a, cutoff):
    mask=a.available.lt(cutoff) & a.issue.gt(cutoff-pd.Timedelta(days=1))
    eligible=a[mask]
    latest=eligible.groupby('storm_id').issue.transform('max')
    return eligible[eligible.issue.eq(latest)].copy()

def assemble(keys,a,g):
    context_rows=[]; clock_rows=[]
    by_advisory={key:df for key,df in g.groupby('advisory_id')}
    by_id=a.set_index('advisory_id')
    for ts,contexts in keys.groupby('cutoff_utc',sort=True):
        cutoff=pd.Timestamp(ts)
        latest=select_active(a,cutoff)
        matches={}
        for storm_id,versions in latest.groupby('storm_id'):
            ids=sorted(versions.advisory_id)
            variants=[]
            for i in ids:
                grp=by_advisory.get(i)
                variant={}
                if grp is not None:
                    for c,rows in grp.groupby('county_fips'):
                        ordered=rows.sort_values(['upper_ft','segment'],ascending=[False,True])
                        top=ordered.iloc[0]
                        variant[c]=(float(top.upper_ft),str(top.segment))
                variants.append(variant)
            for i in ids:
                u=by_id.loc[i]
                clock_rows.append(dict(cutoff_utc=ts,storm_id=storm_id,advisory_id=i,issued_utc=u.issued_utc,available_utc=u.available_utc,source_url=u.source_url))
            for county in contexts.county_fips:
                items=[v.get(county) for v in variants]
                if any(x is None for x in items) or len({x[0] for x in items})!=1:continue
                matches.setdefault(county,[]).append((items[0][0],ids[0],items[0][1]))
        for row in contexts.itertuples():
            candidates=sorted(matches.get(row.county_fips,[]),key=lambda x:(-x[0],x[1],x[2]))
            record=dict(context_id=row.context_id,county_fips=row.county_fips,cutoff_utc=ts,active_cyclones=latest.storm_id.nunique(),
                        eligible_advisories='|'.join(sorted(latest.advisory_id)),surge_ft=np.nan,source_advisory='',segment='',issued_utc='',available_utc='',source_url='')
            if candidates:
                top,i,segment=candidates[0]; u=by_id.loc[i]
                record.update(surge_ft=top,source_advisory=i,segment=segment,issued_utc=u.issued_utc,available_utc=u.available_utc,source_url=u.source_url)
            record['support']='matched numeric range' if candidates else ('no active bulletin' if latest.empty else 'no usable local numeric range')
            context_rows.append(record)
    return pd.DataFrame(context_rows),pd.DataFrame(clock_rows)

def main():
    geoproof=json.loads((GEO/'receipt.json').read_text())
    assert geoproof['segment_counties_sha256']==sha(GEO/'segment_counties.csv') and geoproof['source_sha256']==sha(ARCH/'segments.csv')
    archiveproof=json.loads((ARCH/'receipt.json').read_text())
    assert archiveproof['context_keys_sha256']==sha(OUT/'context_keys.csv')
    for name in ['segments.csv','advisories.csv','active_forecasts.csv','all_versions.csv']:
        assert sha(ARCH/name)==archiveproof['files'][name]
    keys=pd.read_csv(OUT/'context_keys.csv',dtype={'county_fips':str})
    a=load_advisories()
    path=GEO/'segment_counties.csv'
    g=pd.read_csv(path,dtype={'county_fips':str,'advisory_id':str})
    assert set(g.advisory_id)<=set(a.advisory_id) and g.county_fips.str.fullmatch(r'12\d{3}').all()
    assert np.isfinite(g.upper_ft).all() and g.upper_ft.ge(0).all()
    context,clock=assemble(keys,a,g)
    active_source=ARCH/'active_forecasts.csv'
    independently_selected=pd.read_csv(active_source,dtype={'advisory_id':str})
    def identities(frame):
        return set(zip(pd.to_datetime(frame.cutoff_utc,format='mixed',utc=True),frame.storm_id,frame.advisory_id))
    assert identities(clock)==identities(independently_selected),'Timestamp-selected active records disagree with archive'
    assert len(context)==len(keys) and context.context_id.is_unique
    context.to_csv(OUT/'county_cutoff_forecasts.csv',index=False)
    clock.to_csv(OUT/'active_advisories.csv',index=False)
    df=collect()
    joined=df.merge(context,on=['county_fips','cutoff_utc','context_id'],validate='many_to_one',how='left')
    assert joined.support.notna().all() and len(joined)==len(df)
    m=joined.surge_ft.notna()
    assert pd.to_datetime(joined.loc[m,'available_utc'],format='mixed',utc=True).lt(pd.to_datetime(joined.loc[m,'cutoff_utc'],utc=True)).all()
    assert pd.to_datetime(joined.cutoff_utc,utc=True).le(pd.to_datetime(joined.open_date,utc=True)).all()
    cols=['id','split','storm','storm_name','baseline','surge_ft','county_fips','cutoff_utc','context_id','source_advisory','support']
    for name,rows in [('development',joined[joined.split.isin(['train','validation'])]),('test_features',joined[joined.split.eq('test')]),('later_features',joined[joined.split.eq('later')])]:
        fields=cols+(['observed'] if name=='development' else [])
        p=OUT/(name+'.parquet');temp=p.with_suffix('.part')
        rows[fields].to_parquet(temp,index=False);temp.replace(p)
    joined['has_numeric']=joined.surge_ft.notna()
    joined['triggered']=joined.surge_ft.ge(6)
    counts=joined.groupby(['split','storm','storm_name'],as_index=False).agg(n=('id','size'),numeric=('has_numeric','sum'),triggered=('triggered','sum'),contexts=('context_id','nunique'))
    counts.to_csv(OUT/'coverage.csv',index=False)
    files=[OUT/f for f in ['development.parquet','test_features.parquet','later_features.parquet','coverage.csv','context_keys.csv','county_cutoff_forecasts.csv','active_advisories.csv']]
    sources=[ARCH/'receipt.json',GEO/'receipt.json',ARCH/'advisories.csv',ARCH/'segments.csv',active_source,path,ROOT/'prepare_keys.py',ROOT/'protocol.json',Path(__file__)]
    r=dict(status='PASS',created_utc=datetime.now(timezone.utc).isoformat(),sha256={str(p.relative_to(ROOT)):sha(p) for p in files+sources},
           cutoff_count=keys.cutoff_utc.nunique(),contexts=len(keys),numeric=int(context.surge_ft.notna().sum()),triggering_contexts=int(context.surge_ft.ge(6).sum()),
           no_claim_event_join=True)
    tmp=OUT/'receipt.part';tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(OUT/'receipt.json')
    print(counts.to_string(index=False))

if __name__=='__main__':main()
