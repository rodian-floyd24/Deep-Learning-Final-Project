"""Join twelve frozen forecast vectors to sealed 2024 outcomes; publish one paired comparison."""
import fcntl
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MODEL=HERE/'models/run_01'
CLAIMS=HERE/'claims/prepared'
FAMILIES=('gamma','hybrid','adjustment')
ARMS=('none','24h','72h','24h_72h')
COLS=[f'{m}_{a}' for m in FAMILIES for a in ARMS]


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path): return json.loads(path.read_text())
def now(): return datetime.now(timezone.utc).isoformat()


def dump(path,document):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def measures(y,p):
    e=p-y
    sse=np.square(e).sum()
    var=np.square(y-y.mean()).sum()
    return dict(n=len(y),rmse=float(np.sqrt(sse/len(y))),mae=float(np.abs(e).mean()),r2=float(1-sse/var) if var>0 else None,
                bias=float(e.mean()),predicted_total=float(p.sum()),observed_total=float(y.sum()),
                predicted_to_observed=float(p.sum()/y.sum()),sse=float(sse),under_n=int((e<0).sum()))


def check_ids(frame):
    require(frame.id.is_unique and not frame.id.isna().any(),'Duplicate or missing identifiers')


def forecast_check(frame):
    check_ids(frame)
    value=frame[COLS].to_numpy(float)
    require(np.isfinite(value).all() and (value>0).all(),'Invalid severity predictions')


def summarize(frame,split):
    results=[]
    y=frame.observed.to_numpy(float)
    for model in FAMILIES:
        base=measures(y,frame[model+'_none'].to_numpy(float))
        for arm in ARMS:
            row=measures(y,frame[model+'_'+arm].to_numpy(float))
            gain=base['rmse']-row['rmse']
            results.append(dict(split=split,model=model,arm=arm,**row,rmse_gain_vs_no_rain=gain,
                    rmse_gain_pct_vs_no_rain=100*gain/base['rmse'],mae_gain_vs_no_rain=base['mae']-row['mae']))
    return pd.DataFrame(results)


def check_existing(final,binding):
    receipt=read(final/'receipt.json')
    require(receipt['binding']==binding,'This fresh year already has a different committed comparison')
    for name,digest in receipt['outputs'].items():
        require(sha(final/name)==digest,'Damaged published comparison: '+name)


def run():
    final=HERE/'comparison'
    freshfile=MODEL/'fresh/predictions.parquet'
    record=MODEL/'fresh/prediction_receipt.json'
    freeze=MODEL/'model_freeze.json'
    replay=MODEL/'validation_replay.json'
    rain_receipt=HERE/'rain/receipt.json'
    weatherfile=HERE/'rain/claims_fresh.parquet'
    protocol=HERE/'protocol.json'
    source=read(CLAIMS/'fresh_manifest.json')
    timing=read(record)
    require(timing['predictions_sha256']==sha(freshfile) and timing['model_freeze_sha256']==sha(freeze),
            'Forecast receipt does not match forecasts and model freeze')
    frozen=read(freeze)
    require(frozen['rain_source_receipt_sha256']==sha(rain_receipt) and timing['validation_replay_sha256']==sha(replay)
            and timing['feature_only'] is True and frozen['fresh_outcomes_accessed'] is False,'Forecast provenance differs')
    for filename,h in frozen['model_and_development_files_sha256'].items():
        require(sha(MODEL/filename)==h,'Frozen artifact differs: '+filename)
    common=frozen['common_training_thresholds_2025usd']
    th90,th99=float(common['p90']),float(common['p99'])
    require(0<th90<th99,'Invalid training severity thresholds')
    binding={'protocol':sha(protocol),'code':sha(Path(__file__)),'rain_receipt':sha(rain_receipt),'weather_fresh':sha(weatherfile),'pre_outcome_audit':sha(HERE/'audit/asof.json'),
             'claims_acquisition':sha(HERE/'claims/source/manifest.json'),'claims_manifest':sha(CLAIMS/'fresh_manifest.json'),
             'ids':sha(CLAIMS/'id_fresh.npy'),'target':source['target']['sha256'],'model_freeze':sha(freeze),
             'validation_replay':sha(replay),'validation_predictions':sha(MODEL/'validation_predictions.parquet'),
             'fresh_forecast_receipt':sha(record),'fresh_predictions':sha(freshfile)}
    check=read(HERE/'audit/asof.json')
    require(check['status']=='PASS' and check['rain_receipt_sha256']==sha(rain_receipt),'Independent issuance audit missing or stale')
    with (HERE/'.joint_score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if final.exists():
            check_existing(final,binding);return
        state=HERE/'scoring_state.json'
        if state.exists(): require(read(state)['binding']==binding,'Earlier attempted comparison has different inputs')
        frame=pd.read_parquet(freshfile)
        forecast_check(frame)
        require(set(frame.columns)=={'id',*COLS},'Fresh file must be outcome-free')
        validation=pd.read_parquet(MODEL/'validation_predictions.parquet');forecast_check(validation)
        require('observed' in validation and np.isfinite(validation.observed).all() and (validation.observed>0).all(),'Invalid validation labels')
        require(not np.intersect1d(frame.id,validation.id).size,'Paired partitions overlap')
        val=summarize(validation,'validation')
        weather=pd.read_parquet(weatherfile);check_ids(weather)
        meta=pd.read_parquet(CLAIMS/'metadata_fresh.parquet');check_ids(meta)
        allids=np.load(CLAIMS/'id_fresh.npy',allow_pickle=False)
        require(np.array_equal(allids,meta.id) and set(weather.id)==set(allids),'Fresh claim order or weather coverage mismatch')
        meta=meta.merge(weather[['id','rain_eligible','rain24_mm','rain72_mm']],on='id',how='left',validate='one_to_one',sort=False)
        eligible=meta.intake_valid.astype(bool) & meta.rain_eligible.astype(bool)
        expected=meta[eligible]
        require(len(frame)>0 and np.array_equal(frame.id,expected.id),'Forecast IDs differ from the source common cohort')
        rain=expected[['rain24_mm','rain72_mm']].to_numpy()
        require(np.isfinite(rain).all() and (rain>=0).all() and (rain[:,1]+1e-9>=rain[:,0]).all(),'Invalid nested rainfall')
        require(pd.to_datetime(expected.dateOfLoss).dt.year.eq(2024).all() and pd.to_datetime(expected.openDate).ge(pd.to_datetime(expected.dateOfLoss)).all(),'Invalid fresh chronology')
        selected=val.loc[val.groupby('model',sort=False).rmse.idxmin(),['model','arm','rmse']].rename(columns={'rmse':'validation_rmse'})
        commit={'binding':binding,'status':'forecasts_committed','utc':now(),'rows':len(frame),'selected_on_validation':selected.to_dict('records')}
        dump(state,commit)
        try:
            target_file=HERE/'claims'/source['target']['path']
            require(sha(target_file)==binding['target'],'Sealed outcome digest mismatch')
            y=np.load(target_file,allow_pickle=False)
            require(y.shape==allids.shape and np.isfinite(y).all() and (y>0).all(),'Target vector differs from the positive cohort')
            pairs=expected[['id','dateOfLoss','openDate','countyCode','eventDesignationNumber','rain24_mm','rain72_mm']].copy()
            pairs['observed']=y[eligible.to_numpy()]
            pairs=pairs.merge(frame,on='id',how='left',validate='one_to_one',sort=False)
            require(np.array_equal(pairs.id,frame.id),'Join changed forecast order')
            fresh=summarize(pairs,'fresh')
            selected=selected.merge(fresh,on=['model','arm'],validate='one_to_one')
            month=pd.to_datetime(pairs.dateOfLoss).dt.strftime('%Y-%m')
            y=pairs.observed.to_numpy()
            bands=np.where(y>=th99,'P99 and above',np.where(y>=th90,'P90 to below P99','Below P90'))
            group_rows=[]
            event=pairs.eventDesignationNumber.astype('string').fillna('Unassigned').replace({'':'Unassigned','0':'Unassigned','0.0':'Unassigned'})
            delay=(pd.to_datetime(pairs.openDate)-pd.to_datetime(pairs.dateOfLoss)).dt.days.to_numpy()
            delays=np.select([delay==0,delay<=2,delay<=7],['same day','1-2 days','3-7 days'],default='8+ days')
            for by,keys in [('loss_month',month.to_numpy()),('training_threshold',bands),('county',pairs.countyCode.to_numpy()),
                            ('event_designation',event.to_numpy(dtype=str)),('intake_delay',delays)]:
                for key in sorted(set(keys)):
                    mask=keys==key
                    for family in FAMILIES:
                        base=pairs.loc[mask,family+'_none'].to_numpy()
                        both=pairs.loc[mask,family+'_24h_72h'].to_numpy()
                        a=measures(y[mask],base);b=measures(y[mask],both)
                        group_rows.append(dict(grouping=by,group=key,model=family,n=int(mask.sum()),
                           observed_total=a['observed_total'],baseline_rmse=a['rmse'],both_rmse=b['rmse'],baseline_mae=a['mae'],both_mae=b['mae'],
                           baseline_ratio=a['predicted_to_observed'],both_ratio=b['predicted_to_observed'],
                           both_under_n=b['under_n'],baseline_minus_both_sse=float(np.sum((base-y[mask])**2-(both-y[mask])**2))))
            groups=pd.DataFrame(group_rows)
            for (by,model),part in groups.groupby(['grouping','model']):
                c=fresh[fresh.model==model].set_index('arm')
                require(part.n.sum()==len(frame),'Subgroup counts differ')
                np.testing.assert_allclose(part.baseline_minus_both_sse.sum(),c.at['none','sse']-c.at['24h_72h','sse'],rtol=1e-10,atol=1)
            with tempfile.TemporaryDirectory(dir=HERE,prefix='.publish-') as tmpdir:
                stage=Path(tmpdir)/'comparison';stage.mkdir()
                pairs.to_parquet(stage/'paired_fresh.parquet',index=False)
                for name,df in [('validation_metrics',val),('fresh_metrics',fresh),('validation_selected_fresh',selected),('fresh_groups',groups)]:
                    df.to_csv(stage/(name+'.csv'),index=False)
                outputs={p.name:sha(p) for p in stage.iterdir()}
                dump(stage/'receipt.json',dict(binding=binding,forecasts_committed_utc=commit['utc'],completed_utc=now(),
                        fresh_n=len(frame),validation_n=len(validation),thresholds=common,outputs=outputs))
                stage.rename(final)
            dump(state,dict(commit,status='complete',receipt_sha256=sha(final/'receipt.json')))
        except Exception as exc:
            dump(state,dict(commit,status='failed',reason=str(exc)));raise


if __name__=='__main__':
    run()
