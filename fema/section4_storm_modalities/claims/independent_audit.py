"""Independent claim-by-claim reconstruction of the released storm comparison and selection.

Run after scoring. Uses Python's compensated fsum and per-storm partitions. Does not
import the scorer, training code, or their metric functions.
"""
from datetime import datetime, timezone
from math import fsum, isclose, sqrt
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

CLAIMS = Path(__file__).resolve().parent
STUDY = CLAIMS.parent
PROJECT = STUDY.parent
RUN = STUDY / 'models/run_01'
COMPARISON = STUDY / 'comparison'
ARMS = ('baseline','text','radar','both','scalar','text_step12','radar_step12','both_step12')
BRANCHES = ('text','radar','both')


def read(path):
    return json.loads(path.read_text())


def fingerprint(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def assert_close(x,y,item):
    if not isclose(float(x),float(y),rel_tol=2e-12,abs_tol=2e-7):
        raise ValueError(f'{item} disagreement: {x} versus {y}')


def groups(pairs):
    by = {}
    y = pairs.observed.to_numpy(dtype='float64')
    for storm, rows in pairs.groupby('storm',sort=True).indices.items():
        by[storm] = {
            'n':len(rows),
            'sums':{arm:fsum(np.square(pairs[arm].to_numpy(dtype='float64')[rows] - y[rows])) for arm in ARMS}
        }
    return by


def measures(by, arm, omitted=None):
    vals = [(group['n'],group['sums'][arm]) for id_,group in by.items() if id_ != omitted]
    n = sum(count for count,_ in vals)
    m = len(vals)
    mse = [s/count for count,s in vals]
    return {'n_claims':n,'n_storms':m,'claim_rmse':sqrt(fsum(s for _,s in vals)/n),
            'storm_rmse':sqrt(fsum(mse)/m),'mean_storm_rmse':fsum(map(sqrt,mse))/m}


def validate_metrics(pairs, by, table):
    assert len(table) == len(ARMS) and set(table.model) == set(ARMS)
    lookup=table.set_index('model',verify_integrity=True)
    for key in ARMS:
        row = lookup.loc[key]
        m = measures(by,key)
        for column, ours in [('n',m['n_claims']),('storms',m['n_storms']),('claim_rmse',m['claim_rmse']),
                             ('storm_rmse',m['storm_rmse']),('mean_per_storm_rmse',m['mean_storm_rmse']),
                             ('observed_total',fsum(pairs.observed)),('predicted_total',fsum(pairs[key])),
                             ('claim_mae',fsum(abs(pairs[key] - pairs.observed))/len(pairs))]:
            assert_close(row[column],ours,'validation ' + key + ' ' + column)


def verify_paired_sources(pairs, issued, labels, roster):
    assert pairs.id.is_unique and roster.id.is_unique and issued.id.is_unique and labels.id.is_unique
    assert set(pairs.id) == set(issued.id) and set(labels.id) == set(roster.loc[roster.split.eq('test'),'id'])
    par = issued.set_index('id').loc[pairs.id]
    for key in ('storm','context_id',*ARMS):
        np.testing.assert_array_equal(pairs[key],par[key])
    link = roster.set_index('id').loc[pairs.id]
    assert link.split.eq('test').all()
    for key, source in [('storm','storm_id'),('context_id','context_id'),('storm_name','storm_name'),
                         ('loss_date','loss_date'),('open_date','open_date'),('weather_day','weather_day'),('county_fips','county_fips')]:
        np.testing.assert_array_equal(pairs[key],link[source])
    np.testing.assert_array_equal(pairs.observed,labels.set_index('id').loc[pairs.id,'y'])
    # Verify labels against both original releases, independently of the custody file's row ordering.
    for src in read(CLAIMS / 'withheld/receipt.json')['sources']:
        idfile, yfile = PROJECT / src['id_source'], PROJECT / src['target_source']
        assert fingerprint(idfile) == src['id_sha256'] and fingerprint(yfile) == src['target_sha256']
        ids = np.load(idfile,mmap_mode='r',allow_pickle=False)
        y = np.load(yfile,mmap_mode='r',allow_pickle=False)
        index = pd.Index(ids)
        assert index.is_unique and y.shape == ids.shape
        use = pairs.id.isin(index)
        assert use.any()
        np.testing.assert_array_equal(y[index.get_indexer(pairs.id[use])],pairs.loc[use,'observed'])
    baseline = pd.read_parquet(CLAIMS / 'test_forecasts.parquet',columns=['id','baseline']).set_index('id')
    np.testing.assert_array_equal(baseline.loc[pairs.id,'baseline'],pairs.baseline)


def main():
    score_receipt=COMPARISON / 'score_receipt.json'
    receipt=read(score_receipt)
    assert receipt['status']=='PASS'
    commit=read(COMPARISON / 'pre_score_commit.json')
    freeze=read(RUN / 'model_freeze.json')
    issued=read(RUN / 'heldout_receipt.json')
    binding=commit['binding']
    times=[freeze['frozen_utc'],issued['created_utc'],commit['created_utc'],receipt['scored_utc']]
    assert sorted(times)==times and (freeze['heldout_payments_accessed'] is False) and (issued['feature_only'] is True)
    assert fingerprint(COMPARISON / 'pre_score_commit.json')==receipt['commit_sha256']
    for folder, manifest in [(COMPARISON,receipt['files_sha256']),(RUN,freeze['files_sha256'])]:
        for filename,dig in manifest.items():
            assert fingerprint(folder / filename)==dig
    for key,path in [('forecasts_sha256',RUN / 'heldout_forecasts.parquet'),('model_freeze_sha256',RUN / 'model_freeze.json'),
                     ('features_sha256',STUDY / 'inputs/test_features.npz'),('vocabulary_sha256',STUDY / 'inputs/vocabulary.json'),
                     ('validation_replay_sha256',RUN / 'validation_replay.json')]:
        assert fingerprint(path)==issued[key]==binding[key]
    code_paths={'experiment.py':RUN.parent / 'experiment.py','design.json':RUN.parent / 'design.json',
                'pilot/demo.py':PROJECT / 'section4_multimodal/demo/demo.py','study/protocol.json':STUDY / 'protocol.json'}
    assert freeze['source_sha256']=={k:fingerprint(p) for k,p in code_paths.items()}
    assert fingerprint(STUDY / 'inputs/development.npz')==freeze['development_sha256']
    assert fingerprint(CLAIMS / 'withheld/test_labels.parquet')==receipt['test_labels_sha256']==binding['expected_test_labels_sha256']
    assert fingerprint(STUDY / 'score.py')==binding['source_sha256']
    pairs=pd.read_parquet(COMPARISON / 'paired_test.parquet')
    valid=pd.read_parquet(RUN / 'validation_pairs.parquet')
    roster=pd.read_parquet(CLAIMS / 'roster.parquet')
    verify_paired_sources(pairs,pd.read_parquet(RUN / 'heldout_forecasts.parquet'),
                          pd.read_parquet(CLAIMS / 'withheld/test_labels.parquet'),roster)
    vsource=pd.read_parquet(CLAIMS / 'development.parquet').set_index('id',verify_integrity=True).loc[valid.id]
    np.testing.assert_array_equal(vsource.y,valid.observed)
    np.testing.assert_array_equal(vsource.baseline,valid.baseline)
    assert set(valid.id).isdisjoint(set(pairs.id)) and set(valid.storm).isdisjoint(set(pairs.storm))
    assert set(pairs.storm).isdisjoint(freeze['cohorts']['train']['storms'])
    with np.load(STUDY / 'inputs/development.npz',allow_pickle=False) as dev:
        mask = dev['split'].astype(str) == 'train'
        y, b, storms = (dev[k][mask] for k in ['y','baseline','storm'])
        cross, second = [], []
        for storm in np.unique(storms):
            focus = storms == storm
            group_y, group_b = y[focus], b[focus]
            cross.append(fsum(group_y * group_b)/len(group_y))
            second.append(fsum(group_b * group_b)/len(group_b))
        scalar = min(2.,max(.5,fsum(cross)/fsum(second)))
    assert_close(scalar,freeze['scalar'],'training-only scalar')
    for table in (valid,pairs):
        np.testing.assert_allclose(table.scalar,table.baseline * scalar,rtol=2e-12,atol=1e-7)
    stored=read(RUN / 'validation_replay.json')
    assert stored['fresh_process'] and stored['status']=='PASS' and stored['max_abs_difference']==0.
    assert fingerprint(RUN / 'validation_pairs.parquet')==stored['validation_pairs_sha256']
    val=groups(valid)
    validate_metrics(valid,val,pd.read_csv(RUN / 'validation_metrics.csv',float_precision='round_trip'))
    history=pd.read_csv(RUN / 'checkpoint_selection.csv',float_precision='round_trip')
    assert set(history.model)==set(BRANCHES)
    for key in BRANCHES:
        matches=history[history.model==key].set_index('step',verify_integrity=True)
        assert set(matches.index)==set(freeze['design']['checkpoint_candidates'])
        selected=min(matches.index,key=lambda step:(matches.loc[step,'storm_rmse'],step))
        assert selected==freeze['selected_steps'][key]==binding['selected_steps'][key]==issued['selected_steps'][key]
        for step,arm in [(0,'baseline'),(selected,key),(12,key+'_step12')]:
            check=measures(val,arm)
            for metric in ('claim_rmse','storm_rmse'):
                assert_close(matches.loc[step,metric],check[metric],('selection',key,step,metric))
        if selected==0:
            np.testing.assert_array_equal(valid[key],valid.baseline)
            np.testing.assert_array_equal(pairs[key],pairs.baseline)
    by=groups(pairs)
    summary=pd.read_csv(COMPARISON / 'summary.csv',float_precision='round_trip').set_index('model',verify_integrity=True)
    per=pd.read_csv(COMPARISON / 'by_storm.csv',float_precision='round_trip').set_index(['model','storm'],verify_integrity=True)
    leave=pd.read_csv(COMPARISON / 'leave_one_storm_out.csv',float_precision='round_trip').set_index(['model','omitted'],verify_integrity=True)
    checks=0
    worst=0.
    def check(actual,wanted,item):
        nonlocal checks,worst
        assert_close(actual,wanted,item)
        if 'rmse' in item[-1]:
            worst=max(worst,abs(actual-wanted))
        checks+=1
    expected={(arm,storm) for arm in ARMS for storm in by}
    assert set(summary.index)==set(ARMS) and set(per.index)==expected==set(leave.index)
    for arm in ARMS:
        for omit in [None,*by]:
            row=summary.loc[arm] if omit is None else leave.loc[(arm,omit)]
            ours=measures(by,arm,omit)
            ref=measures(by,'baseline',omit)
            for metric in ('claim_rmse','storm_rmse'):
                ours['delta_'+metric]=ours[metric]-ref[metric]
            for metric,value in ours.items():
                check(row[metric],value,(arm,omit,metric))
        for storm,g in by.items():
            row=per.loc[(arm,storm)]
            fitted=sqrt(g['sums'][arm]/g['n'])
            ref=sqrt(g['sums']['baseline']/g['n'])
            for metric,value in [('rmse',fitted),('baseline_rmse',ref),('delta_rmse',fitted-ref),('n_claims',g['n']),('squared_error_sum',g['sums'][arm])]:
                check(row[metric],value,(arm,storm,metric))
    original=PROJECT / 'section4_rainfall'
    historic_keys=np.load(original / 'models/run_01/common_validation_ids.npy',allow_pickle=False)
    historic_meta=pd.read_parquet(original / 'claims/prepared/metadata_validation.parquet',columns=['id','openDate']).set_index('id')
    latest=historic_meta.loc[historic_keys,'openDate'].max()
    chosen=[key for key in by if pairs.loc[pairs.storm.eq(key),'loss_date'].min()>latest]
    assert len(chosen)>1
    later=pd.read_csv(COMPARISON / 'later_storms.csv',float_precision='round_trip').set_index('model',verify_integrity=True)
    assert set(later.index)==set(ARMS) and later.included_storms.eq(','.join(sorted(chosen))).all()
    subs={key:by[key] for key in chosen}
    for arm in ARMS:
        ours,ref=measures(subs,arm),measures(subs,'baseline')
        for metric in ('claim_rmse','storm_rmse'):
            ours['delta_'+metric]=ours[metric]-ref[metric]
        for metric,value in ours.items():
            check(later.loc[arm,metric],value,(arm,'later storms',metric))
    report={'status':'PASS','audited_utc':datetime.now(timezone.utc).isoformat(),'checksum_score_receipt':fingerprint(score_receipt),
            'audit_implementation_sha256':fingerprint(Path(__file__)),'reconstruction':'math.fsum of individual squared errors partitioned by entire cyclone',
            'n_paired_test':len(pairs),'n_storms':len(by),'n_validation':len(valid),'validation_step_selection':freeze['selected_steps'],
            'later_storms':sorted(chosen),'latest_historic_baseline_validation_open':str(latest.date()),'n_models':len(ARMS),'training_only_scalar':scalar,'test_summary_by_storm_jackknife_later_numeric_checks':checks,'maximum_RMSE_discrepancy_USD':worst,
            'freeze_validation_replay_and_input_hashes_verified':True,'release_source_label_and_prediction_vectors_match':True}
    tmp=CLAIMS / 'independent_audit.partial'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(CLAIMS / 'independent_audit.json')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
