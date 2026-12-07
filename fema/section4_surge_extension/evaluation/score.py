"""Join mature observed building payments only after the two feature-only forecast vectors are committed."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sys
import gzip
import json
import numpy as np
import pandas as pd

from issue import HERE,PROJECT,ROOT,read,sha
sys.path.insert(0,str(ROOT/'source'))
import acquire


def outcomes(event):
    _,state,year,_=event
    query=acquire.filt(state,year)
    cols=['id','amountPaidOnBuildingClaim','asOfDate']
    rows,count,first=acquire.load_page('payments',query,cols,0)
    pages=[first]
    for skip in range(5000,count,5000):
        more,total,page=acquire.load_page('payments',query,cols,skip)
        assert count==total
        rows.extend(more);pages.append(page)
    out=pd.DataFrame(rows)
    assert out.id.is_unique and out.id.is_monotonic_increasing
    return out,pages


def score(d,scope):
    rows=[]
    for model in ['baseline','adjusted']:
        sq=(d.observed-d[model])**2
        y=d.observed.sum()
        pred=d[model].sum()
        signed=y-pred
        rmse=np.sqrt(sq.mean())
        storm_rmse=np.sqrt(sq.groupby(d.storm).mean().mean())
        if model=='baseline':
            ref=abs(signed),rmse,storm_rmse
        rows.append(dict(scope=scope,model=model,claims=len(d),storms=d.storm.nunique(),triggered=int(d.triggered.sum()),
                         observed=y,predicted=pred,signed_gap=signed,absolute_gap=abs(signed),gap_closed=ref[0]-abs(signed),
                         claim_rmse=rmse,storm_rmse=storm_rmse,delta_claim_rmse=rmse-ref[1],delta_storm_rmse=storm_rmse-ref[2],
                         joint_pass=bool(model=='adjusted' and abs(signed)<ref[0] and rmse<=ref[1] and storm_rmse<=ref[2])))
    return rows


def main():
    issue=read(HERE/'issue.json')
    assert issue['issued_sha256']==sha(HERE/'issued.parquet') and issue['payments_requested'] is False
    for file,digest in issue['inputs_sha256'].items():assert sha(PROJECT/file)==digest,file
    d=pd.read_parquet(HERE/'issued.parquet')
    src=read(ROOT/'source/receipt.json')
    assert acquire.api.signature()==src['release']
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(outcomes,acquire.EVENTS))
    assert acquire.api.signature()==src['release']
    for event,(data,pages) in zip(acquire.EVENTS,result):
        proof=src['by_storm'][event[0]]
        ids=[]
        for page in proof['pages']:
            with gzip.open(ROOT/'source'/page['file'],'rt') as f: ids.extend(r['id'] for r in json.load(f)['NfipClaims'])
        assert ids==data.id.tolist()
        assert acquire.date(data.asOfDate).eq(pd.Timestamp(src['as_of'],tz='UTC')).all()
    payments=pd.concat([x[0] for x in result],ignore_index=True)
    assert payments.id.is_unique and payments.amountPaidOnBuildingClaim.gt(0).all()
    pairs=d.merge(payments[['id','amountPaidOnBuildingClaim']],on='id',how='left',validate='one_to_one')
    cpi=pd.read_csv(PROJECT/'data/raw/cpi_annual.csv').set_index('year').cpi
    pairs['observed']=pairs.pop('amountPaidOnBuildingClaim')*(float(cpi.loc[2025])/pairs.yearOfLoss.map(cpi))
    assert pairs.observed.gt(0).all() and np.isfinite(pairs.observed).all() and len(pairs)==len(d)
    pairs.to_parquet(HERE/'pairs.parquet',index=False)
    later=pairs[pairs.yearOfLoss.ge(2023)]
    rows=score(pairs,'All three storms')+score(later,'Beryl and Ophelia')+score(pairs[pairs.triggered],'Triggered claims')
    for name,g in pairs.groupby('storm_name'):
        rows.extend(score(g,name))
        if name!='Ida':rows.extend(score(pairs[pairs.storm_name.ne(name)],'Without '+name))
    summary=pd.DataFrame(rows);summary.to_csv(HERE/'scores.csv',index=False)
    bygroup=[]
    for name,g in pairs.groupby('storm_name'):
        for label,mask in [('No numeric forecast',g.surge_ft.isna()),('Below six feet',g.surge_ft.lt(6)),('At least six feet',g.triggered)]:
            if not mask.any():continue
            s=score(g[mask],label)[1]
            bygroup.append(dict(storm=name,band=label,claims=s['claims'],dollars_added=(g.loc[mask,'adjusted']-g.loc[mask,'baseline']).sum(),observed=s['observed'],signed_gap=s['signed_gap'],delta_claim_rmse=s['delta_claim_rmse']))
    pd.DataFrame(bygroup).to_csv(HERE/'trigger_groups.csv',index=False)
    receipt=dict(scored_utc=datetime.now(timezone.utc).isoformat(),forecast_issue_sha256=sha(HERE/'issue.json'),
                 paired_sha256=sha(HERE/'pairs.parquet'),scores_sha256=sha(HERE/'scores.csv'),cpi_sha256=sha(PROJECT/'data/raw/cpi_annual.csv'),release=src['release'],source_pages=[p for _,pages in result for p in pages])
    (HERE/'scores_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(summary[summary.model.eq('adjusted')][['scope','triggered','gap_closed','delta_claim_rmse','delta_storm_rmse','joint_pass']].to_string(index=False),flush=True)


if __name__=='__main__':main()
