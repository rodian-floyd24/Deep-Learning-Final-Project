"""Score previously serialized forecasts on released labels in 2025 dollars."""
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from issue import HERE, ROOT, PROJECT, read, sha
import json

ARMS=['baseline','six_foot','height_gate','claim_gate']
def quantities(d,p):
    sq=(d.observed-p)**2
    gap=float(d.observed.sum()-p.sum())
    return dict(predicted=p.sum(),gap=gap,absolute_gap=abs(gap),claim_rmse=np.sqrt(sq.mean()),storm_rmse=np.sqrt(sq.groupby(d.storm).mean().mean()))

def summarize(d,scope):
    ref=quantities(d,d.baseline)
    rows=[]
    for arm in ARMS:
        q=quantities(d,d[arm])
        rows.append(dict(scope=scope,arm=arm,n=len(d),storms=d.storm.nunique(),six_eligible=int(d.surge_ft.ge(6).sum()),raised=int(d[arm].ne(d.baseline).sum()),
             observed=d.observed.sum(),**q,gap_reduction=ref['absolute_gap']-q['absolute_gap'],delta_claim_rmse=q['claim_rmse']-ref['claim_rmse'],
             delta_storm_rmse=q['storm_rmse']-ref['storm_rmse'],joint_pass=bool(q['absolute_gap']<ref['absolute_gap'] and q['claim_rmse']<=ref['claim_rmse'] and q['storm_rmse']<=ref['storm_rmse'])))
    return rows

def allocation(d,scope):
    eligible=d.surge_ft.ge(6)
    extra=(d.claim_gate-d.baseline).sum()
    budget=d.baseline[eligible].sum()
    factor=1+extra/budget if budget else 1
    uniform=d.baseline.where(~eligible,d.baseline*factor)
    np.testing.assert_allclose(uniform.sum(),d.claim_gate.sum(),rtol=1e-13)
    q=quantities(d,d.claim_gate)
    control=quantities(d,uniform)
    return dict(scope=scope,added=extra,uniform_factor=factor,eligible=eligible.sum(),raised=d.claim_gate.ne(d.baseline).sum(),
        gate_claim_rmse=q['claim_rmse'],uniform_claim_rmse=control['claim_rmse'],delta_claim_rmse=q['claim_rmse']-control['claim_rmse'],
        gate_storm_rmse=q['storm_rmse'],uniform_storm_rmse=control['storm_rmse'],delta_storm_rmse=q['storm_rmse']-control['storm_rmse'])

def main():
    issued=read(HERE/'issue.json')
    for key,digest in issued['input_sha256'].items():assert sha(PROJECT/key)==digest,key
    target=ROOT/'source/payments.parquet';receipt=read(ROOT/'source/payment_receipt.json')
    assert sha(target)==receipt['output_sha256'] and receipt['issue_sha256']==sha(HERE/'issue.json') and sha(HERE/'issued.parquet')==issued['issued_sha256']
    pairs=pd.read_parquet(HERE/'issued.parquet')
    y=pd.read_parquet(target)
    assert pairs.id.is_unique and y.id.is_unique and len(y)==len(pairs)==issued['claims']
    pairs=pairs.merge(y,on='id',how='left',validate='one_to_one')
    cpi=pd.read_csv(PROJECT/'data/raw/cpi_annual.csv').set_index('year').cpi
    pairs['observed']=pairs.pop('amountPaidOnBuildingClaim')*(cpi.loc[2025]/pairs.yearOfLoss.map(cpi))
    assert np.all(np.isfinite(pairs.observed)&pairs.observed.gt(0))
    pairs.to_parquet(HERE/'pairs.parquet',index=False)
    active=pairs.surge_ft.ge(6)
    active_events=pairs[pairs.storm.isin(pairs.loc[active,'storm'])]
    scopes=[('All storms',pairs),('Active storms',active_events),('Six-foot claims',pairs[active])]
    for name,g in pairs.groupby('storm_name'):
        scopes.extend([(name,g),('Without '+name,pairs[pairs.storm_name.ne(name)])])
    rows=[]
    for scope,d in scopes:rows.extend(summarize(d,scope))
    pd.DataFrame(rows).to_csv(HERE/'scores.csv',index=False)
    alloc=[allocation(d,scope) for scope,d in scopes]
    pd.DataFrame(alloc).to_csv(HERE/'equal_dollars.csv',index=False)
    summary=dict(status='PASS',scored_utc=datetime.now(timezone.utc).isoformat(),scoring_units='2025 CPI-U dollars',cpi_sha256=sha(PROJECT/'data/raw/cpi_annual.csv'),
        issued_sha256=issued['issued_sha256'],source_receipt_sha256=sha(ROOT/'source/payment_receipt.json'),pairs_sha256=sha(HERE/'pairs.parquet'),
        scores_sha256=sha(HERE/'scores.csv'),allocation_sha256=sha(HERE/'equal_dollars.csv'))
    (HERE/'score_receipt.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(pd.DataFrame(rows).query("scope=='All storms'")[['arm','raised','gap_reduction','delta_claim_rmse','delta_storm_rmse','joint_pass']].to_string(index=False),flush=True)

if __name__=='__main__':main()
