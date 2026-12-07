"""Independently recompute earlier-period model selection, issued forecasts and all paired metrics."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
NEW=HERE.parent
PROJECT=NEW.parent
OLD=PROJECT/'section4_storm_modalities'
MODEL=NEW/'model'
DIG=NEW/'diagnosis'
PREP=PROJECT/'section4_rainfall/claims/prepared'
ORIG=OLD/'models/run_01'
ARMS=['baseline','scalar','selected','full']


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def check(x,y,tag):
    if not isclose(x,y,rel_tol=4e-12,abs_tol=8e-6):
        raise AssertionError((tag,x,y))


def cell(r, breaks):
    n,c=r.policyCount,r.coverage_nominal
    if pd.notna(n) and isfinite(n) and n>1: code='multipolicy'
    elif pd.isna(c) or not isfinite(c) or c<0: code='coverage_missing'
    elif c<=250000: code='coverage_through_250k'
    else: code='coverage_over_250k'
    b=1+sum(1 for split in breaks if r.baseline>split)
    return code+'/'+str(b)


def with_cells(frame,meta,breaks):
    assert frame.id.is_unique and meta.id.is_unique
    ordered=frame.merge(meta,on='id',how='left',validate='one_to_one',indicator=True)
    assert ordered._merge.eq('both').all()
    ordered['key']=[cell(row,breaks) for row in ordered.itertuples()]
    return ordered


def check_fit(state,receipt):
    assert state['test_outcomes_accessed'] is False and receipt['feature_only']
    assert sha(MODEL/'freeze.json')==receipt['freeze_sha256'] and sha(MODEL/'test_forecasts.parquet')==receipt['forecast_sha256']
    for root,files in [(MODEL,state['files_sha256']),(PROJECT,state['fit_inputs_sha256']),(PROJECT,receipt['input_sha256'])]:
        for name,h in files.items():
            assert sha(root/name)==h,name
    with np.load(OLD/'inputs/development.npz',allow_pickle=False) as z:
        d=pd.DataFrame({c:z[c] for c in ['id','split','storm','baseline','y']}).rename(columns={'y':'observed'})
    roster=pd.read_parquet(OLD/'claims/roster.parquet',columns=['id','storm_id','open_date','loss_date']).set_index('id').loc[d.id]
    assert np.array_equal(roster.storm_id.to_numpy(),d.storm.to_numpy())
    for split,end in [('train',2019),('validation',2021)]:
        assert roster.open_date.to_numpy()[d.split.eq(split)].max()<np.datetime64(f'{end}-01-01')
    history=pd.concat([pd.read_parquet(PREP/f'metadata_{s}.parquet',columns=['id','coverage_nominal','policyCount']) for s in ('train','validation')])
    b=sorted(d.loc[d.split.eq('train'),'baseline'])
    def quant(p):
        i=(len(b)-1)*p
        j=int(i)
        return b[j]+(b[j+1]-b[j])*(i-j)
    breaks=[quant(1/3),quant(2/3)]
    np.testing.assert_allclose(breaks,state['baseline_tertiles'],atol=1e-9,rtol=1e-14)
    allcells=with_cells(d,history,breaks)
    fit=allcells[allcells.split.eq('train')].copy()
    assert len(fit)==state['fit_claims'] and set(fit.storm)==set(state['fit_storms'])
    n=Counter(fit.storm)
    fit['w']=[1/n[s] for s in fit.storm]
    fact={}
    for name,model_mult in state['cell_multiplier'].items():
        group=fit.loc[fit.key.eq(name)]
        if len(group):
            ws=group.w
            neff=fsum(ws)**2/fsum(ws**2)
            oe=fsum(ws*group.observed)/fsum(ws*group.baseline)
            scale=max(.5,min(2.,1+(oe-1)*neff/(neff+100)))
        else:scale=1.
        check(scale,model_mult,name)
        fact[name]=scale
    val=allcells[allcells.split.eq('validation')].copy()
    assert len(val)==state['validation_claims'] and set(val.storm)==set(state['validation_storms'])
    f=val.key.map(fact).to_numpy(float)
    y=val.observed.to_numpy(float)
    base=val.baseline.to_numpy(float)
    rows=pd.read_csv(MODEL/'validation_selection.csv').set_index('weight')
    assert list(rows.index)==[0.,.25,.5,.75,1.]
    choices=[]
    bounds=None
    for w in rows.index:
        pred=base*(1+w*(f-1))
        metric=summarize(val.storm,y,pred)
        for target,k in [('abs_gap','absolute_gap'),('obs_minus_pred','signed_gap'),('predicted','predicted'),('observed','observed'),
                         ('claim_rmse','claim_rmse'),('storm_rmse','storm_rmse')]:
            check(rows.loc[w,target],metric[k],(w,k))
        if w==0: bounds=(metric['claim_rmse'],metric['storm_rmse'])
        feasible=metric['claim_rmse']<=bounds[0] and metric['storm_rmse']<=bounds[1]
        assert feasible==rows.loc[w,'rmse_feasible']
        if feasible:choices.append((metric['absolute_gap'],w))
    assert min(choices)[1]==state['selected_weight']
    return breaks,fact


def summarize(storms, y, pred):
    # Extended precision claim reductions and direct within-storm masks, independent of score.py.
    y=np.asarray(y,dtype=np.longdouble)
    p=np.asarray(pred,dtype=np.longdouble)
    err=y-p
    sq=err*err
    storm=np.asarray(storms)
    within=[np.mean(sq[storm==s],dtype=np.longdouble) for s in sorted(set(storm))]
    g=err.sum(dtype=np.longdouble)
    return dict(n=len(y),storms=len(within),observed=float(y.sum()),predicted=float(p.sum()),
                signed_gap=float(g),absolute_gap=float(abs(g)),claim_rmse=float(np.sqrt(sq.mean())),
                storm_rmse=float(np.sqrt(np.mean(within,dtype=np.longdouble))))


def verify():
    r=load(HERE/'receipt.json')
    assert r['status']=='PASS'
    for root,files in [(HERE,r['files']),(PROJECT,r['input_hashes'])]:
        for name,h in files.items():assert sha(root/name)==h,name
    freeze=load(MODEL/'freeze.json')
    issued=load(MODEL/'test_forecast_receipt.json')
    assert freeze['frozen_utc']<=issued['issued_utc']<=r['scored_utc']
    breaks,factors=check_fit(freeze,issued)
    pairs=pd.read_parquet(HERE/'paired_test.parquet').set_index('id',verify_integrity=True).sort_index()
    old=pd.read_parquet(OLD/'comparison/paired_test.parquet').set_index('id',verify_integrity=True).sort_index()
    reference=load(OLD/'comparison/score_receipt.json')
    assert sha(OLD/'comparison/paired_test.parquet')==reference['files_sha256']['paired_test.parquet']
    forecast=pd.read_parquet(MODEL/'test_forecasts.parquet').set_index('id',verify_integrity=True).sort_index()
    original=pd.read_parquet(ORIG/'heldout_forecasts.parquet',columns=['id','baseline','scalar']).set_index('id',verify_integrity=True).sort_index()
    assert pairs.index.equals(old.index) and pairs.index.equals(forecast.index) and pairs.index.equals(original.index)
    assert sorted(set(pairs.loss_date.dt.year))==[2021,2022,2023,2024]
    assert not set(pairs.storm)&set(freeze['fit_storms']+freeze['validation_storms'])
    for v in ['storm','storm_name','loss_date','baseline','scalar','observed']:
        np.testing.assert_array_equal(pairs[v],old[v])
    for v in ['baseline','selected','full','storm']:
        np.testing.assert_array_equal(pairs[v],forecast[v])
    for v in ['baseline','scalar']:
        np.testing.assert_array_equal(pairs[v],original[v])
    scalar=load(ORIG/'model_freeze.json')['scalar']
    np.testing.assert_array_equal(pairs.scalar,pairs.baseline*scalar)
    dx=load(DIG/'receipt.json')
    assert sha(DIG/'claim_decomposition.parquet')==dx['data_sha256']['claim_decomposition.parquet']
    meta=pd.read_parquet(DIG/'claim_decomposition.parquet',columns=['id','coverage_nominal','policyCount'])
    reconstructed=with_cells(pairs.reset_index(),meta,breaks).set_index('id')
    np.testing.assert_array_equal(reconstructed.key,forecast.cell)
    new_factor=reconstructed.key.map(factors).to_numpy(dtype=float)
    for k,w in [('selected',freeze['selected_weight']),('full',1.0)]:
        np.testing.assert_allclose(reconstructed.baseline*(1+w*(new_factor-1)),forecast[k],atol=1e-7,rtol=1e-13)
    assert forecast.drop(columns='storm').columns.tolist()==['baseline','cell','full_multiplier','selected','full']
    baseline_gap=dx['totals']['net_gap']
    check(np.sum((pairs.observed-pairs.baseline).to_numpy(np.longdouble)),baseline_gap,'earlier decomposition')
    validation=pd.read_parquet(ORIG/'validation_pairs.parquet').merge(pd.read_parquet(MODEL/'validation_forecasts.parquet')[['id','selected','full']],on='id',validate='one_to_one')
    cut=load(OLD/'claims/baseline_chronology.json')['validation']['latest_open_date']
    dates=pairs.groupby('storm').loss_date.min()
    panels={'2020 validation':validation,'2021-2024':pairs,'2021-2023':pairs[pairs.loss_date.dt.year<=2023],
            '2024':pairs[pairs.loss_date.dt.year==2024],
            'After comparator validation openings':pairs[pairs.storm.isin(dates.index[dates.gt(cut)])]}
    sizes={}; flag={}; counters={'rows':0,'metrics':0}
    def compare(frame, entries, key):
        reference=summarize(frame.storm,frame.observed,frame.baseline)
        assert set(entries.arm)==set(ARMS) and len(entries)==len(ARMS)
        for row in entries.itertuples():
            ours=summarize(frame.storm,frame.observed,frame[row.arm])
            ours.update(gap_reduction=reference['absolute_gap']-ours['absolute_gap'],
                        delta_claim_rmse=ours['claim_rmse']-reference['claim_rmse'],delta_storm_rmse=ours['storm_rmse']-reference['storm_rmse'])
            ours['pct_gap_closed']=100*ours['gap_reduction']/reference['absolute_gap']
            passed=ours['gap_reduction']>0 and ours['delta_claim_rmse']<=0 and ours['delta_storm_rmse']<=0
            for k,v in ours.items():
                check(getattr(row,k),v,(key,row.arm,k))
                counters['metrics']+=1
            assert passed==row.passes_all_three
            if key in panels: flag[key][row.arm]=bool(passed)
            counters['rows']+=1
    summ=pd.read_csv(HERE/'summary.csv')
    full=pd.read_csv(HERE/'by_storm.csv')
    leave=pd.read_csv(HERE/'leave_one_out.csv')
    assert set(summ.period)==set(panels)
    for key,frame in panels.items():
        flag[key]={}
        compare(frame,summ[summ.period.eq(key)],key)
        sizes[key]={'n':len(frame),'storms':frame.storm.nunique()}
    assert set(full.period)==set(leave.omitted)==set(pairs.storm_name.unique())
    for name in full.period.unique():
        group=pairs.storm_name.eq(name)
        compare(pairs[group],full[full.period.eq(name)],('storm',name))
        compare(pairs[~group],leave[leave.omitted.eq(name)],('omit',name))
    changes={}
    for arm in ARMS:
        diff=(pairs[arm]-pairs.baseline).to_numpy(np.longdouble)
        shifts=[df[arm].to_numpy(np.longdouble).sum()-df.baseline.to_numpy(np.longdouble).sum() for _,df in pairs.groupby('storm')]
        check(np.sum(shifts),diff.sum(),('storm adjustment reconciliation',arm))
        changes[arm]=float(diff.sum())
    record={'status':'PASS','audited_utc':datetime.now(timezone.utc).isoformat(),'method':'Independent per-claim reductions with NumPy longdouble and direct per-storm masking; independent cell assignment, training estimation and validation blend selection.',
            'numeric_rows_verified':counters['rows'],'numeric_checks':counters['metrics'],'panels':sizes,'passes_all_three':flag,
            'verified_blend':freeze['selected_weight'],'verified_prior_scalar':scalar,'incremental_predicted_dollars_2021_2024':changes,
            'original_signed_gap_verified':baseline_gap,'independent_code_sha256':sha(Path(__file__)),'score_receipt_sha256':sha(HERE/'receipt.json')}
    tmp=HERE/'independent.partial'
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    tmp.replace(HERE/'independent.json')
    print(json.dumps(record,indent=2))

if __name__=='__main__':verify()
