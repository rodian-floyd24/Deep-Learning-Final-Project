"""Freeze a matched set of issued forecasts, join the sealed outcomes, and score entire storms."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE / 'models/run_01'
OUT = HERE / 'comparison'
INPUT = HERE / 'inputs'
CLAIMS = HERE / 'claims'
MODELS = ('baseline', 'text', 'radar', 'both', 'scalar', 'text_step12', 'radar_step12', 'both_step12')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def metrics(counts, sse):
    assert np.all(counts > 0) and np.all(sse >= 0)
    mses = sse / counts
    return dict(n_claims=int(sum(counts)), n_storms=len(counts),
                claim_rmse=math.sqrt(sum(sse) / sum(counts)), storm_rmse=math.sqrt(np.mean(mses)),
                mean_storm_rmse=np.mean(np.sqrt(mses)))


def compare(pairs):
    storm_ids, groups, counts = np.unique(pairs.storm, return_inverse=True, return_counts=True)
    names = pairs.drop_duplicates('storm').set_index('storm').storm_name.to_dict()
    totals = {}
    for key in MODELS:
        residual = pairs[key].to_numpy(dtype='float64') - pairs.observed.to_numpy(dtype='float64')
        totals[key] = np.bincount(groups, weights=residual**2, minlength=len(counts))
    baseline = metrics(counts, totals['baseline'])
    summary, per, leave = [], [], []
    for key in MODELS:
        sse = totals[key]
        whole = metrics(counts, sse)
        for k in ('claim_rmse', 'storm_rmse'):
            whole['delta_'+k] = whole[k] - baseline[k]
        summary.append(dict(model=key, **whole))
        for i,storm in enumerate(storm_ids):
            rmse = math.sqrt(sse[i] / counts[i])
            reference = math.sqrt(totals['baseline'][i] / counts[i])
            per.append(dict(storm=storm, storm_name=names[storm], model=key, n_claims=int(counts[i]),
                            rmse=rmse, baseline_rmse=reference, delta_rmse=rmse-reference, squared_error_sum=sse[i]))
            keep = storm_ids != storm
            subset = metrics(counts[keep],sse[keep])
            base = metrics(counts[keep],totals['baseline'][keep])
            leave.append(dict(omitted=storm, omitted_name=names[storm], model=key, **subset,
                        delta_claim_rmse=subset['claim_rmse']-base['claim_rmse'],
                        delta_storm_rmse=subset['storm_rmse']-base['storm_rmse']))
    return tuple(pd.DataFrame(a) for a in (summary,per,leave))


def run():
    OUT.mkdir(exist_ok=True)
    receipt, freeze, replay = [read(RUN/f) for f in ('heldout_receipt.json','model_freeze.json','validation_replay.json')]
    pack = read(INPUT/'receipt.json')
    seal = read(CLAIMS/'withheld/receipt.json')
    assert pack['status']=='PASS' and receipt['feature_only'] and replay['status']=='PASS'
    for rel, expected in pack['sha256'].items():
        assert sha(HERE/rel)==expected, rel
    for rel, expected in freeze['files_sha256'].items():
        assert sha(RUN/rel)==expected, rel
    hashes = dict(forecasts_sha256=sha(RUN/'heldout_forecasts.parquet'), model_freeze_sha256=sha(RUN/'model_freeze.json'),
                  validation_replay_sha256=sha(RUN/'validation_replay.json'), features_sha256=sha(INPUT/'test_features.npz'),
                  vocabulary_sha256=sha(INPUT/'vocabulary.json'))
    assert all(receipt[k]==v for k,v in hashes.items())
    assert seal['roster_sha256']==sha(CLAIMS/'roster.parquet')
    pairs = pd.read_parquet(RUN/'heldout_forecasts.parquet')
    assert pairs.id.is_unique and set(pairs.columns)=={'id','storm','context_id',*MODELS}
    assert (pairs[list(MODELS)]>0).all().all() and np.isfinite(pairs[list(MODELS)]).all().all()
    with np.load(INPUT/'test_features.npz',allow_pickle=False) as source:
        assert 'y' not in source.files
        for key in ('id','storm','baseline'):
            np.testing.assert_array_equal(pairs[key],source[key])
        np.testing.assert_array_equal(pairs.context_id,source['context_ids'][source['context_index']])
    for name,step in freeze['selected_steps'].items():
        if step==0:
            np.testing.assert_array_equal(pairs[name],pairs.baseline)
    assert sorted(pairs.storm.unique())==receipt['storms'] and len(pairs)==receipt['n_claims']
    criteria = pd.read_csv(RUN/'checkpoint_selection.csv')
    for name,g in criteria.groupby('model'):
        assert freeze['selected_steps'][name]==int(g.sort_values(['storm_rmse','step']).iloc[0].step)
    roster = pd.read_parquet(CLAIMS/'roster.parquet')
    info = roster[roster.split.eq('test')].set_index('id').loc[pairs.id]
    np.testing.assert_array_equal(info.storm_id,pairs.storm)
    np.testing.assert_array_equal(info.context_id,pairs.context_id)
    assert not set(info.storm_id) & set(roster.loc[roster.split.ne('test'),'storm_id'])
    for col in ('storm_name','loss_date','open_date','weather_day','county_fips'):
        pairs[col]=info[col].to_numpy()
    binding = dict(**hashes, source_sha256=sha(Path(__file__)), protocol_sha256=sha(HERE/'protocol.json'),
                   input_receipt_sha256=sha(INPUT/'receipt.json'), forecast_receipt_sha256=sha(RUN/'heldout_receipt.json'),
                   expected_test_labels_sha256=seal['test_labels_sha256'], selected_steps=freeze['selected_steps'],
                   n_claims=len(pairs), storms=receipt['storms'])
    commit = OUT/'pre_score_commit.json'
    if commit.exists():
        assert read(commit)['binding']==binding, 'Different forecasts already committed'
    else:
        write(commit,dict(created_utc=now(),binding=binding))
    # The first analytic opening of the held-out payments follows the forecast commitment.
    targets = CLAIMS/'withheld/test_labels.parquet'
    assert sha(targets)==seal['test_labels_sha256']
    label = pd.read_parquet(targets)
    assert label.id.is_unique and len(label)==seal['rows']
    np.testing.assert_array_equal(np.sort(label.id),np.sort(roster.loc[roster.split.eq('test'),'id']))
    pairs['observed']=label.set_index('id').loc[pairs.id,'y'].to_numpy(dtype='float64')
    assert np.isfinite(pairs.observed).all() and pairs.observed.gt(0).all()
    summary,per,leave=compare(pairs)
    # Separate chronology sensitivity: the fixed comparator's last original validation opening was 2023-08-11.
    later_storms = pairs.groupby('storm').loss_date.min().loc[lambda dates: dates.gt(pd.Timestamp('2023-08-11'))].index
    later,_,_ = compare(pairs.loc[pairs.storm.isin(later_storms)])
    later['included_storms'] = ','.join(sorted(later_storms))
    for row in summary.itertuples():
        r=per[per.model==row.model]
        np.testing.assert_allclose([row.claim_rmse,row.storm_rmse],
            [np.sqrt(np.average(r.rmse**2,weights=r.n_claims)),np.sqrt(np.mean(r.rmse**2))],rtol=2e-13)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage=Path(tmp)
        pairs.to_parquet(stage/'paired_test.parquet',index=False)
        for name, frame in [('summary',summary),('by_storm',per),('leave_one_storm_out',leave),('later_storms',later)]:
            frame.to_csv(stage/(name+'.csv'),index=False)
        files={p.name:sha(p) for p in stage.iterdir()}
        for p in stage.iterdir():
            p.replace(OUT/p.name)
    write(OUT/'score_receipt.json',dict(status='PASS',scored_utc=now(),commit_sha256=sha(commit),
                test_labels_sha256=seal['test_labels_sha256'],files_sha256=files))
    print(summary.to_string(index=False))


if __name__=='__main__':
    run()
