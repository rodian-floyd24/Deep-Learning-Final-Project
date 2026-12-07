"""Score the committed four forecasts on interim positive building payments for Isaias."""
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from prepare import HERE, PROJECT, put, read, sha


def main():
    cr=HERE/'issue_receipt.json'
    proof=HERE/'feature_receipt.json'
    rec=read(cr)
    info=read(proof)
    forecast=HERE/'issued_2026.parquet'
    assert rec['feature_only'] and rec['forecasts_sha256']==sha(forecast)
    assert rec['scoring_code_sha256']==sha(HERE/'score.py') and rec['feature_receipt_sha256']==sha(proof)
    assert rec['freeze_sha256']==sha(HERE.parent/'model/freeze.json')
    assert rec['prior_scalar_freeze_sha256']==sha(PROJECT/'section4_storm_modalities/models/run_01/model_freeze.json')
    assert rec['features_sha256']==sha(HERE/'features_2026.parquet')
    tab=pd.read_parquet(forecast)
    raw=PROJECT/info['raw_target_ref']
    idfile=PROJECT/info['original_id_ref']
    assert raw.is_file() and sha(raw)==rec['target_expected_sha256'] and sha(idfile)==rec['ids_expected_sha256']
    ids=np.load(idfile,allow_pickle=False)
    observed=np.load(raw,allow_pickle=False)
    assert len(ids)==len(observed) and pd.Index(ids).is_unique
    locations=pd.Index(ids).get_indexer(tab.id)
    assert np.min(locations)>=0 and len(set(locations))==rec['n']
    tab['observed']=observed[locations]
    assert np.all(np.isfinite(tab.observed)) and tab.observed.gt(0).all()
    assert tab.storm.nunique()==1 and set(tab.storm)==set(rec['storms'])
    obs=math.fsum(tab.observed)
    stats=[]
    for name in rec['models']:
        error=tab[name]-tab.observed
        predicted=math.fsum(tab[name])
        su=math.fsum(x*x for x in error)
        rmse=math.sqrt(su/len(error))
        assert abs(rmse-np.sqrt(np.square(error).mean())) < 1e-8
        stats.append(dict(model=name,claims=len(tab),storms=tab.storm.nunique(), observed=obs,
                          predicted=predicted,obs_minus_pred=obs-predicted,absolute_gap=abs(obs-predicted),
                          claim_rmse=rmse,storm_rmse=rmse))
    summary=pd.DataFrame(stats)
    base=summary.iloc[0]
    for metric in ['absolute_gap','claim_rmse','storm_rmse']:
        summary['delta_'+metric]=summary[metric]-base[metric]
    summary['pass_all']=(summary.delta_absolute_gap<0)&(summary.delta_claim_rmse<=0)&(summary.delta_storm_rmse<=0)
    pairs=HERE/'paired_2026.parquet'
    table=HERE/'summary_2026.csv'
    tab.to_parquet(pairs,index=False)
    summary.to_csv(table,index=False)
    assert pd.read_parquet(pairs).equals(tab)
    audit=pd.read_parquet(pairs)
    for r in summary.itertuples():
        p=audit[r.model].to_numpy(dtype='float64')
        y=audit.observed.to_numpy(dtype='float64')
        e2=(p-y)**2
        reconstructed=((p.sum(),y.sum(),abs(y.sum()-p.sum()),np.sqrt(e2.mean()),
        np.sqrt(pd.DataFrame({'storm':audit.storm,'sq':e2}).groupby('storm').sq.mean().mean())))
        np.testing.assert_allclose(reconstructed,[r.predicted,r.observed,r.absolute_gap,r.claim_rmse,r.storm_rmse],rtol=1e-12,atol=1e-8)
    put(HERE/'score_receipt.json',dict(status='PASS',scored_utc=datetime.now(timezone.utc).isoformat(),
            issue_sha256=sha(cr),paired_sha256=sha(pairs),scores_sha256=sha(table),
            verified_all_four_against_paired_records=True,source_target_sha256=sha(raw),
            one_storm_metrics_coincide=True,observed_unit=info['amount_units']))
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
