"""Recompute the paired endpoints from the published comparison without opening any source payments."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parents[1]
FINAL=HERE/'comparison'
MODELS=('baseline','old_adjusted','adjusted')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def close(x,y,where,atol=1.e-6,rtol=1.e-11):
    if not math.isclose(x,y,abs_tol=atol,rel_tol=rtol):
        raise ValueError(f'{where}: {x} differs from {y}')


def summarize(pairs,model,outcome):
    y=[r[outcome] for r in pairs]
    b=[r['baseline'] for r in pairs]
    pred=[r[model] for r in pairs]
    err=[p-v for p,v in zip(pred,y)]
    err0=[p-v for p,v in zip(b,y)]
    d=[p-v for p,v in zip(pred,b)]
    observed=math.fsum(y); total=math.fsum(pred)
    fall=observed-total
    short0=observed-math.fsum(b)
    gain=abs(short0)-abs(fall)
    sse=math.fsum(e**2 for e in err)
    sse0=math.fsum(e**2 for e in err0)
    n=len(pairs); rmse=math.sqrt(sse/n); d_rmse=rmse-math.sqrt(sse0/n)
    dsse=math.fsum(e**2-eb**2 for e,eb in zip(err,err0))
    return dict(n=n,observed=observed,predicted=total,shortfall=fall,abs_gap=abs(fall),
                predicted_ratio=total/observed,rmse=rmse,mae=math.fsum(abs(e) for e in err)/n,sse=sse,
                gap_reduction=gain,share_gap_removed=gain/abs(short0) if short0 else None,
                rmse_change=d_rmse,sse_change=dsse,raised=sum(v>0 for v in d),lowered=sum(v<0 for v in d),
                unchanged=sum(v==0 for v in d),dollars_up=math.fsum(v for v in d if v>0),
                dollars_down=math.fsum(-v for v in d if v<0),joint_pass=(gain>0 and d_rmse<=0))


def check_table(name,subsets):
    with (FINAL/name).open() as f:
        rows=list(csv.DictReader(f))
    expected={(y,s,m) for y,s in subsets for m in MODELS}
    seen=set()
    passes={}
    for e in rows:
        key=(int(e['year']),e['subset'],e['model'])
        assert key not in seen and key in expected
        seen.add(key)
        pairs,outcome=subsets[key[:2]]
        v=summarize(pairs,key[2],outcome)
        assert set(e)==set(v)|{'year','subset','model'}
        for field,value in v.items():
            actual=e[field]
            if isinstance(value,bool):
                assert actual==str(value),(key,field,actual,value)
            elif value is None:
                assert actual=='',(key,field)
            else:
                close(value,float(actual),(key,field),atol=0.05 if field=='sse_change' else 1e-6)
        if e['model']=='adjusted':
            passes[f'{key[0]} {key[1]}']=v['joint_pass']
    assert seen==expected
    return len(rows),passes


def main():
    receipt=json.loads((FINAL/'receipt.json').read_text())
    assert datetime.fromisoformat(receipt['committed'])<=datetime.fromisoformat(receipt['scored'])
    names=['paired_2025.parquet','paired_2026.parquet','portfolio.csv','groups.csv']
    assert set(receipt['outputs'])==set(names)
    for name in names:
        assert receipt['outputs'][name]==sha(FINAL/name)
    all_rows={}
    for year in (2025,2026):
        rows=pq.read_table(FINAL/f'paired_{year}.parquet').to_pylist()
        folder=(HERE.parent/'section4_large_claims' if year==2025 else HERE)/'claims/prepared'
        ids=np.load(folder/'id_fresh.npy',allow_pickle=False).tolist()
        assert ids==[r['id'] for r in rows] and len(ids)==len(set(ids))
        assert all(r['dateOfLoss'].year==year and r['dateOfLoss']<=r['openDate']<=r['asOfDate'] for r in rows)
        for r in rows:
            assert min(r['baseline'],r['old_adjusted'],r['adjusted'],r['observed'])>0
            assert .0<=r['tail_probability']<=1.0
            close(r['adjusted']-r['baseline'],r['increment'],r['id'])
        all_rows[year]=rows
    last,cur=all_rows[2025],all_rows[2026]
    assert not {r['id'] for r in last}.intersection(r['id'] for r in cur)
    u=receipt['threshold_2025usd']
    old_groups={}
    for r in last:
        raised=r['old_adjusted']>r['baseline']
        large=r['observed']>u
        expected=('TP' if large else 'FP') if raised else ('FN' if large else 'TN')
        assert r['old_group']==expected
        old_groups.setdefault(expected,[]).append(r)
    assert {k:len(v) for k,v in old_groups.items()}=={'TP':15,'TN':236,'FP':55,'FN':6}
    mature=[]
    dates=Counter()
    levels={}
    months={}
    for r in cur:
        elapsed=(r['asOfDate']-r['openDate']).days
        assert r['opening_followup_180d']==(elapsed>=180)
        if elapsed>=180: mature.append(r)
        dates[r['dateOfLoss'].date().isoformat()]+=1
        lv='Realized large' if r['observed']>u else 'At or below threshold'
        levels.setdefault(lv,[]).append(r)
        months.setdefault('Loss month '+r['dateOfLoss'].strftime('%Y-%m'),[]).append(r)
        close(r['observed']/r['cpi_factor']*r['cpi_contemporaneous_factor'],r['observed_alternate_cpi'],r['id'])
    dominant=min(k for k in dates if dates[k]==max(dates.values()))
    assert receipt['modal_loss_date']==dominant and receipt['modal_count']==dates[dominant]
    assert len(mature)==receipt['mature_2026']==13
    subset={(2025,'Retrospective full year'):(last,'observed'),(2026,'All YTD'):(cur,'observed'),
            (2026,'Contemporaneous CPI'):(cur,'observed_alternate_cpi'),(2026,'>=180 days open'):(mature,'observed'),
            (2026,'Omit modal loss date'):([r for r in cur if r['dateOfLoss'].date().isoformat()!=dominant],'observed')}
    groups={(2025,k):(v,'observed') for k,v in old_groups.items()}
    groups.update({(2026,k):(v,'observed') for k,v in dict(levels,**months).items()})
    np_rows,passes=check_table('portfolio.csv',subset)
    ng_rows,_=check_table('groups.csv',groups)
    doc={'status':'PASS','verified_utc':datetime.now().astimezone().isoformat(),'comparison_receipt_sha256':sha(FINAL/'receipt.json'),
         'separate_source_payment_vectors_opened':False,'validated_unique_ids':{y:len(v) for y,v in all_rows.items()},
         'old_FP':55,'old_FN':6,'old_TP':15,'old_TN':236,'eligible_180d':len(mature),'modal_loss_date':dominant,
         'portfolio_metric_rows':np_rows,'subgroup_metric_rows':ng_rows,'retargeted_joint_pass':passes,
         'method':'Recomputed all published endpoints, paired increments, group assignment, price sensitivity and calendar/180-day exclusions using PyArrow dictionaries and Python math.fsum.'}
    out=HERE/'audit/scores.json'
    out.with_suffix('.partial').write_text(json.dumps(doc,indent=2)+'\n')
    out.with_suffix('.partial').replace(out)
    print(json.dumps(doc))


if __name__=='__main__':
    main()
