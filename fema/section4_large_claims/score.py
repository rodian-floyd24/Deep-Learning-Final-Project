"""Score a committed 2025 portfolio once, after model freeze and independent cohort audit."""
import fcntl
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = HERE / 'models/run_01'
PREP = HERE / 'claims/prepared'
FINAL = HERE / 'comparison'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    part = path.with_suffix('.partial')
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    part.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def metrics(actual, predicted):
    err = predicted - actual
    sq = np.dot(err, err)
    observed = float(actual.sum())
    forecast = float(predicted.sum())
    return dict(n=len(actual), observed=observed, predicted=forecast, shortfall=observed-forecast,
                absolute_gap=abs(observed-forecast), predicted_share=forecast/observed,
                rmse=float(np.sqrt(sq/len(err))), mae=float(np.abs(err).mean()), sse=float(sq))


def compare(frame):
    y = frame.observed.to_numpy()
    baseline = metrics(y, frame.baseline.to_numpy())
    adjusted = metrics(y, frame.adjusted.to_numpy())
    gain = baseline['absolute_gap'] - adjusted['absolute_gap']
    rmse_delta = adjusted['rmse'] - baseline['rmse']
    return dict(n=len(y), raised=int((frame.adjusted > frame.baseline).sum()),
                gap_reduction=gain, fraction_gap_removed=gain/baseline['absolute_gap'] if baseline['absolute_gap'] else None,
                rmse_change=rmse_delta, sse_change=adjusted['sse']-baseline['sse'],
                joint_pass=bool(gain > 0 and rmse_delta <= 0),
                **{'base_'+k:v for k,v in baseline.items() if k!='n'},
                **{'adj_'+k:v for k,v in adjusted.items() if k!='n'})


def grouped(frame, kind, key, exclusions=False):
    rows = []
    for value in sorted(set(key)):
        select = (key != value) if exclusions else (key == value)
        if select.any():
            rows.append(dict(grouping=kind, group=str(value), **compare(frame.loc[select])))
    return rows


def check_prediction(frame, freeze):
    needed = {'id','baseline','adjusted','tail_probability','excess_mean','capped_mean','tail_mean','high_risk','increment'}
    require(needed.issubset(frame) and not any(k in frame for k in ('observed', 'actual', 'payment','y')),
            'Missing features or unexpected outcomes in frozen forecasts')
    require(frame.id.is_unique and frame.id.notna().all(),'Invalid forecast identifiers')
    cols = list(needed - {'id','high_risk'})
    require(np.isfinite(frame[cols]).all().all(),'Nonfinite forecasts')
    u, w = float(freeze['threshold_2025usd']), float(freeze['selected_weight'])
    q = float(freeze['risk_gate_threshold'])
    require(u > 0 and w in (.25,.5,.75,1.) and 0<=q<=1,'Invalid prespecified threshold or weight')
    require(frame.high_risk.dtype==bool and frame.tail_probability.between(0,1).all(),'Invalid risk score')
    require(frame.capped_mean.gt(0).all() and frame.capped_mean.le(u+1e-8).all() and frame.excess_mean.gt(0).all() and frame.baseline.gt(0).all(),
            'Invalid predictive severity inputs')
    np.testing.assert_array_equal(frame.high_risk, frame.tail_probability >= q)
    np.testing.assert_allclose(frame.tail_mean, frame.capped_mean + frame.tail_probability*frame.excess_mean, rtol=1e-12)
    increment = np.where(frame.high_risk, np.maximum(frame.tail_mean-frame.baseline, 0.), 0.)
    np.testing.assert_allclose(frame.increment, increment, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(frame.adjusted, frame.baseline + w*increment, rtol=1e-12, atol=1e-7)
    require(frame.adjusted.ge(frame.baseline).all(),'Forecast decrease conflicts with design')


def run():
    protocol = HERE / 'protocol.json'
    audit_path = HERE / 'audit/cohort.json'
    manifest_path = PREP / 'fresh_manifest.json'
    freeze_path = MODEL / 'model_freeze.json'
    pred_path = MODEL / 'fresh_predictions.parquet'
    receipt_path = MODEL / 'fresh_receipt.json'
    replay = MODEL / 'validation_replay.json'
    audit = read(audit_path)
    manifest = read(manifest_path)
    freeze = read(freeze_path)
    receipt = read(receipt_path)
    require(audit['status']=='PASS' and audit['certified_ids_match'] is True and
            audit['protocol_sha256']==sha(protocol) and audit['metadata_sha256']==sha(PREP/'metadata_fresh.parquet'),
            'Independent cohort audit or protocol binding incomplete')
    require(receipt['feature_only'] is True and receipt['predictions_sha256']==sha(pred_path) and
            receipt['model_freeze_sha256']==sha(freeze_path) and receipt['replay_sha256']==sha(replay), 'Forecast receipt mismatch')
    for filename, digest in freeze['files_sha256'].items():
        require(sha(MODEL/filename)==digest, 'Frozen development file changed: '+filename)
    ids_path = PREP / 'id_fresh.npy'
    metadata_path = PREP / 'metadata_fresh.parquet'
    require(audit['source_manifest_sha256']==sha(HERE/'claims/source/manifest.json') and audit['id_array_file_sha256']==sha(ids_path),
            'Independent audit source checksum mismatch')
    require(manifest['loss_year']==2025 and manifest['metadata']['file_sha256']==sha(metadata_path) and
            manifest['input_sha256'][ids_path.name]==sha(ids_path), 'Prepared source checksum mismatch')
    binding = {p.name:sha(p) for p in [protocol, audit_path, manifest_path, freeze_path, receipt_path, pred_path, replay, ids_path, metadata_path, Path(__file__)]}
    binding['sealed_target_sha256'] = manifest['target']['sha256']
    lock_path = HERE / '.score.lock'
    with lock_path.open('a') as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        if FINAL.is_dir():
            done = read(FINAL/'receipt.json')
            require(binding==done['binding'],'Different scoring inputs after fresh-year publication')
            for name, digest in done['outputs'].items():
                require(sha(FINAL/name)==digest,'Published comparison changed: '+name)
            return
        preds = pd.read_parquet(pred_path)
        check_prediction(preds, freeze)
        meta = pd.read_parquet(metadata_path)
        np.testing.assert_array_equal(meta.id,np.load(ids_path,allow_pickle=False))
        require(meta.id.is_unique and meta.dateOfLoss.dt.year.eq(2025).all(),'Fresh loss-year or identifier mismatch')
        valid = meta.openDate.ge(meta.dateOfLoss) & meta.openDate.le(meta.asOfDate)
        np.testing.assert_array_equal(valid,meta.intake_valid)
        require(len(preds)==int(audit['n'])==int(valid.sum()) and len(preds)>0,'Inconsistent scored row counts')
        rows = meta.loc[valid,['id','dateOfLoss','openDate','asOfDate','countyCode']].merge(preds,on='id',validate='one_to_one',sort=False)
        require(len(rows)==len(preds) and set(rows.id)==set(preds.id),'Forecasts cover a different cohort')
        np.testing.assert_array_equal(rows.id,meta.loc[valid,'id'])
        require(hashlib.sha256(np.asarray(rows.id,dtype='<i8').tobytes()).hexdigest()==audit['ids_sha256'],
                'Score order differs from audited raw FEMA IDs')
        state = HERE / 'scoring_state.json'
        commit = dict(binding=binding, rows=len(rows), timestamp=utc(), status='predictions_committed')
        if state.exists():
            former=read(state)
            require(former['binding']==binding, 'Existing pre-outcome commitment differs')
            commit['timestamp']=former['timestamp']
        write(state,commit)
        target = HERE / 'claims' / manifest['target']['path']
        require(sha(target)==binding['sealed_target_sha256'],'Sealed target changed')
        y = np.load(target,allow_pickle=False)
        require(y.shape==(len(meta),) and np.isfinite(y).all() and (y>0).all(),'Invalid positive severity vector')
        rows['observed']=y[valid.to_numpy()]
        main = compare(rows)
        raised = rows.adjusted > rows.baseline
        delta = rows.adjusted - rows.baseline
        rows['large_observed'] = rows.observed.gt(freeze['threshold_2025usd'])
        rows['raised'] = raised
        rows['squared_error_change'] = delta*(2*(rows.baseline-rows.observed)+delta)
        np.testing.assert_allclose(rows.squared_error_change.sum(),main['sse_change'],rtol=1e-9,atol=0.05)
        month = rows.dateOfLoss.dt.strftime('%Y-%m')
        date = rows.dateOfLoss.dt.strftime('%Y-%m-%d')
        counts = date.value_counts()
        dominant = sorted(counts[counts==counts.max()].index)[0]
        subgroups = grouped(rows,'realized_large',rows.large_observed) + grouped(rows,'risk_gate',rows.high_risk)
        subgroups += grouped(rows,'raised',raised) + grouped(rows,'loss_month',month)
        leave = grouped(rows,'exclude_loss_month',month,True)
        keep = date!=dominant
        if keep.any():
            leave.append(dict(grouping='exclude_modal_date',group=dominant,**compare(rows[keep])))
        for group in set(x['grouping'] for x in subgroups):
            parts = [x for x in subgroups if x['grouping']==group]
            require(sum(x['n'] for x in parts)==len(rows),'Group size mismatch')
            np.testing.assert_allclose(sum(x['sse_change'] for x in parts),main['sse_change'],rtol=1e-9,atol=.05)
        info = dict(summary=main,threshold=float(freeze['threshold_2025usd']),weight=float(freeze['selected_weight']),
                    risk_gate_threshold=float(freeze['risk_gate_threshold']),
                    high_risk=int(rows.high_risk.sum()),raised=int(raised.sum()),realized_above_threshold=int(rows.large_observed.sum()),
                    raised_above_threshold=int((rows.large_observed & raised).sum()),
                    gated_above_threshold=int((rows.large_observed & rows.high_risk).sum()),
                    modal_date=dominant,modal_date_claims=int(counts.max()),added_dollars=float(delta.sum()),
                    largest_adjustment=float(delta.max()),loss_months=int(month.nunique()))
        with tempfile.TemporaryDirectory(dir=HERE,prefix='.results-') as scratch:
            stage=Path(scratch)/'comparison'
            stage.mkdir()
            pd.DataFrame([{'model':name,**metrics(rows.observed.to_numpy(),rows[name].to_numpy())}
                          for name in ['baseline','adjusted']]).to_csv(stage/'portfolio.csv',index=False)
            rows.to_parquet(stage/'paired_fresh.parquet', index=False)
            pd.DataFrame(subgroups).to_csv(stage/'groups.csv',index=False)
            pd.DataFrame(leave).to_csv(stage/'sensitivity.csv',index=False)
            write(stage/'results.json',info)
            outputs={p.name:sha(p) for p in stage.iterdir()}
            write(stage/'receipt.json',dict(binding=binding,committed_utc=commit['timestamp'],scored_utc=utc(),outputs=outputs))
            stage.rename(FINAL)
        write(state,dict(commit,status='complete',receipt_sha256=sha(FINAL/'receipt.json')))
        print(json.dumps(info,indent=2))


if __name__=='__main__':
    run()
