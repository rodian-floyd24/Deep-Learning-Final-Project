"""Commit both sets of frozen forecasts, then evaluate them against observed payments."""
import fcntl
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'section4_large_claims'
MODEL=HERE/'models/run_01'
FINAL=HERE/'comparison'
PREP=HERE/'claims/prepared'
NAMES={'baseline':'No-rain hybrid','old_adjusted':'Previous large-claim rule','adjusted':'Retargeted rule'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, doc):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def source_frame(year, folder, pred, receipt, freeze):
    manifest_file=folder/'fresh_manifest.json'
    manifest=read(manifest_file)
    r=read(receipt)
    require(manifest['loss_year']==r['year']==year and r['feature_only'] is True and
            r['predictions_sha256']==sha(pred) and r['model_freeze_sha256']==sha(freeze) and
            r['feature_manifest_sha256']==sha(manifest_file), 'Feature-only forecast receipt mismatch')
    for name,digest in manifest['input_sha256'].items():
        require(sha(folder/name)==digest, 'Claim source hash mismatch: '+name)
    require(sha(folder.parent/'source/manifest.json')==manifest['source_manifest_sha256'],'Source acquisition hash mismatch')
    meta=pd.read_parquet(folder/'metadata_fresh.parquet')
    ids=np.load(folder/'id_fresh.npy',allow_pickle=False)
    np.testing.assert_array_equal(meta.id,ids)
    dates=pd.to_datetime(meta.dateOfLoss)
    opened=pd.to_datetime(meta.openDate)
    snapshot=pd.to_datetime(meta.asOfDate)
    eligible=(dates.dt.year==year) & opened.ge(dates) & opened.le(snapshot)
    np.testing.assert_array_equal(eligible,meta.intake_valid)
    require(meta.id.is_unique and snapshot.eq(pd.Timestamp('2026-11-16')).all(), 'Inconsistent IDs or time boundary')
    f=pd.read_parquet(pred)
    require(f.id.is_unique and set(f.id)==set(meta.loc[eligible,'id']),'Fresh forecast IDs differ from source')
    required={'id','baseline','adjusted','increment','tail_probability','predicted_residual','high_risk','old_adjusted','old_high_risk'}
    require(required.issubset(f) and not set(f).intersection({'observed','y','actual','amountPaidOnBuildingClaim'}),'Wrong forecast columns')
    require(np.isfinite(f[list(required-{'id','high_risk','old_high_risk'})]).all().all(),'Nonfinite predictors')
    require((f[list(NAMES)]>0).all().all() and f.tail_probability.between(0,1).all(),'Invalid predictions')
    fitted=read(freeze)
    for name,digest in fitted['files_sha256'].items():
        require(sha(freeze.parent/name)==digest,'Frozen model or validation artifact changed: '+name)
    require(fitted['code_sha256']['section4_targeting/protocol.json']==sha(HERE/'protocol.json') and
            fitted['code_sha256']['section4_targeting/models/design.json']==sha(MODEL.parent/'design.json'),'Model and protocol differ')
    require(r['feature_files_sha256']==manifest['input_sha256'],'Inference and verified feature files differ')
    policy=fitted['selected_policy']
    require(policy in ('signed_all','up_all','up_high_risk') and fitted['selected_weight'] in (.25,.5,1.),'Invalid selected rule')
    np.testing.assert_array_equal(f.high_risk, f.tail_probability>=fitted['risk_gate_threshold'])
    capped=np.clip(f.predicted_residual,-.5*f.baseline,2.*f.baseline)
    if policy!='signed_all':
        capped=np.maximum(capped,0)
    if policy=='up_high_risk':
        capped=np.where(f.high_risk,capped,0.)
    np.testing.assert_allclose(f.adjusted, f.baseline+fitted['selected_weight']*capped,atol=1e-8,rtol=1e-12)
    np.testing.assert_allclose(f.adjusted-f.baseline,f.increment,atol=1e-8,rtol=1e-12)
    require(f.old_adjusted.ge(f.baseline).all(),'Prior rule differs from an up-only adjustment')
    cols=['id','openDate','dateOfLoss','asOfDate','countyCode']
    if year==2026:
        cols+=['cpi_factor','cpi_contemporaneous_factor','opening_followup_180d']
    base=meta.loc[eligible,cols].merge(f,on='id',validate='one_to_one',sort=False)
    np.testing.assert_array_equal(base.id,ids[eligible])
    return base,eligible.to_numpy(),manifest


def measure(y,p):
    y=np.asarray(y,dtype=float)
    p=np.asarray(p,dtype=float)
    e=p-y
    actual=float(y.sum())
    total=float(p.sum())
    sse=float(e@e)
    return dict(observed=actual,predicted=total,shortfall=actual-total,abs_gap=abs(actual-total),
                predicted_ratio=total/actual,rmse=float(np.sqrt(sse/len(y))),mae=float(np.abs(e).mean()),sse=sse)


def summarize(rows,year,subset):
    y=rows.observed.to_numpy()
    ref=measure(y,rows.baseline)
    records=[]
    for model in NAMES:
        m=measure(y,rows[model])
        d=rows[model].to_numpy()-rows.baseline.to_numpy()
        gap=ref['abs_gap']-m['abs_gap']
        rmse_delta=m['rmse']-ref['rmse']
        sse_delta=m['sse']-ref['sse']
        np.testing.assert_allclose(np.sum(d*(2*(rows.baseline.to_numpy()-y)+d)),sse_delta,rtol=5e-10,atol=.1)
        records.append(dict(year=year,subset=subset,model=model,n=len(y),**m,
                            gap_reduction=gap,share_gap_removed=gap/ref['abs_gap'] if ref['abs_gap'] else None,
                            rmse_change=rmse_delta,sse_change=sse_delta,
                            raised=int((d>0).sum()),lowered=int((d<0).sum()),unchanged=int((d==0).sum()),
                            dollars_up=float(np.maximum(d,0).sum()),dollars_down=float(np.maximum(-d,0).sum()),
                            joint_pass=bool(gap>0 and rmse_delta<=0)))
    return records


def run():
    freeze=MODEL/'model_freeze.json'
    f26=MODEL/'fresh_predictions.parquet'
    r26=MODEL/'fresh_receipt.json'
    f25=HERE/'retrospective_2025/predictions.parquet'
    r25=f25.parent/'prediction_receipt.json'
    oldpairs=PRIOR/'comparison/paired_fresh.parquet'
    oldreceipt=PRIOR/'comparison/receipt.json'
    oldfreeze=PRIOR/'models/run_01/model_freeze.json'
    u=float(read(oldfreeze)['threshold_2025usd'])
    require(sha(oldpairs)==read(oldreceipt)['outputs'][oldpairs.name] and
            sha(oldfreeze)==read(oldreceipt)['binding'][oldfreeze.name],'Previous holdout identities differ')
    current,mask,manifest=source_frame(2026,PREP,f26,r26,freeze)
    past,_,_=source_frame(2025,PRIOR/'claims/prepared',f25,r25,freeze)
    prior=pd.read_parquet(oldpairs,columns=['id','baseline','adjusted','high_risk','raised','large_observed','observed'])
    require(prior.id.is_unique and set(prior.id)==set(past.id),'Retrospective audit IDs differ')
    prior=prior.set_index('id').loc[past.id].reset_index()
    np.testing.assert_allclose(prior.baseline,past.baseline,rtol=1e-12,atol=1e-7)
    np.testing.assert_allclose(prior.adjusted,past.old_adjusted,rtol=1e-12,atol=1e-7)
    np.testing.assert_array_equal(prior.high_risk,past.old_high_risk)
    past['observed']=prior.observed.to_numpy()
    old_up=prior.raised.to_numpy()
    tail=prior.large_observed.to_numpy()
    np.testing.assert_array_equal(tail,past.observed>u)
    past['old_group']=np.select([old_up&tail,old_up&~tail,~old_up&tail],['TP','FP','FN'],default='TN')
    require((past.old_group=='FP').sum()==55 and (past.old_group=='FN').sum()==6,'Original case memberships differ')
    lag=(current.asOfDate-current.openDate).dt.days
    np.testing.assert_array_equal(current.opening_followup_180d,lag>=180)
    require(current.cpi_factor.between(.5,1.5).all() and current.cpi_contemporaneous_factor.between(.5,1.5).all(),'Bad dollar index')
    require(not(set(current.id)&set(past.id)),'Claim IDs repeated between evaluation years')
    binding={name:sha(file) for name,file in [('design',MODEL.parent/'design.json'),('protocol',HERE/'protocol.json'),
            ('model_freeze',freeze),('forecasts_2026',f26),('forecasts_2025',f25),('receipt_2026',r26),('receipt_2025',r25),
            ('manifest_2026',PREP/'fresh_manifest.json'),('prior_pairs',oldpairs),('prior_receipt',oldreceipt),('scoring_source',Path(__file__))]}
    binding['target_2026']=manifest['target']['sha256']
    with (HERE/'.score.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if FINAL.is_dir():
            prev=read(FINAL/'receipt.json')
            require(prev['binding']==binding,'Published holdout has different evidence')
            for name,digest in prev['outputs'].items():
                require(sha(FINAL/name)==digest,'Published result changed')
            return
        state=HERE/'commit.json'
        if state.exists():
            commit=read(state)
            require(commit['binding']==binding,'Original commitment differs')
        else:
            commit=dict(utc=utc(),binding=binding,n_2026=len(current),n_2025=len(past))
            write(state,commit)
        target=PREP.parent/manifest['target']['path']
        require(sha(target)==binding['target_2026'],'Sealed 2026 target hash mismatch')
        y=np.load(target,allow_pickle=False)
        require(y.shape==mask.shape and np.isfinite(y).all() and (y>0).all(),'Invalid severity target')
        current['observed']=y[mask]
        modal=current.dateOfLoss.value_counts()
        dominant=min(modal[modal==modal.max()].index)
        current['observed_alternate_cpi']=current.observed/current.cpi_factor*current.cpi_contemporaneous_factor
        rows=summarize(current,2026,'All YTD')+summarize(past,2025,'Retrospective full year')
        def append_if(frame, label):
            if len(frame):
                rows.extend(summarize(frame,2026,label))
        append_if(current.loc[current.opening_followup_180d],'>=180 days open')
        append_if(current.loc[current.dateOfLoss!=dominant],'Omit modal loss date')
        append_if(current.assign(observed=current.observed_alternate_cpi),'Contemporaneous CPI')
        group_rows=[]
        for label,part in past.groupby('old_group'):
            group_rows.extend(summarize(part,2025,label))
        for large,part in current.groupby(current.observed>u):
            group_rows.extend(summarize(part,2026,'Realized large' if large else 'At or below threshold'))
        for label,part in current.groupby(current.dateOfLoss.dt.strftime('%Y-%m')):
            group_rows.extend(summarize(part,2026,'Loss month '+label))
        with tempfile.TemporaryDirectory(dir=HERE,prefix='.build-') as tmp:
            s=Path(tmp)/'comparison'
            s.mkdir()
            current.to_parquet(s/'paired_2026.parquet',index=False)
            past.to_parquet(s/'paired_2025.parquet',index=False)
            pd.DataFrame(rows).to_csv(s/'portfolio.csv',index=False)
            pd.DataFrame(group_rows).to_csv(s/'groups.csv',index=False)
            outputs={p.name:sha(p) for p in s.iterdir()}
            write(s/'receipt.json',dict(binding=binding,outputs=outputs,committed=commit['utc'],scored=utc(),
                  modal_loss_date=str(dominant.date()),modal_count=int(modal.max()),threshold_2025usd=u,
                  mature_2026=int(current.opening_followup_180d.sum()),open_to_snapshot_days=[int(lag.min()),int(lag.max())]))
            s.rename(FINAL)
        for r in rows[:6]:
            print(r['year'],r['model'],r['n'],r['predicted'],r['observed'],r['rmse'],r['joint_pass'])


if __name__=='__main__':
    run()
