"""Commit alternative Florence bulletin wording forecasts without reading any outcomes."""
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from issue import HERE, ROOT, read, sha, apply, predict

def main():
    primary=read(HERE/'issue.json')
    assert sha(HERE/'issued.parquet')==primary['issued_sha256']
    w=ROOT/'weather/wording'
    proof=read(w/'receipt.json')
    assert proof['status']=='PASS' and proof['county_forecasts_sha256']==sha(w/'county_forecasts.csv')
    assert proof['primary_sha256']==read(ROOT/'weather/receipt.json')['county_forecasts_sha256']
    frame=pd.read_parquet(HERE/'issued.parquet')
    weather=pd.read_csv(w/'county_forecasts.csv',dtype={'county_fips':str})
    keys=['context_id','county_fips','cutoff_utc']
    assert weather.context_id.is_unique and set(frame.context_id)==set(weather.context_id)
    prior=frame.surge_ft.copy()
    columns=[c for c in weather.columns if c not in keys]
    frame=frame.drop(columns=columns).merge(weather,on=keys,how='left',validate='many_to_one')
    assert len(frame)==primary['claims']
    diff=~frame.surge_ft.fillna(-1).eq(prior.fillna(-1)) 
    assert set(frame.loc[diff,'storm_name'])=={'Florence'} and prior[diff].isna().all()
    fit=read(ROOT/'claim_rule/freeze.json')
    frame['six_foot']=np.where(frame.surge_ft.ge(6),frame.baseline*fit['factor'],frame.baseline)
    frame['height_gate']=predict(frame.baseline,frame.surge_ft)
    gated=apply(frame,fit)
    frame['claim_gate']=gated.prediction
    frame['claim_score']=gated.score
    path=HERE/'wording_issued.parquet'
    receipt=HERE/'wording_issue.json'
    if receipt.exists():
        assert read(receipt)['issued_sha256']==sha(path) and frame.equals(pd.read_parquet(path));return
    assert not (HERE/'scores.csv').exists() and not (ROOT/'source/payments.parquet').exists()
    frame.to_parquet(path,index=False)
    receipt.write_text(json.dumps(dict(committed_utc=datetime.now(timezone.utc).isoformat(),issued_sha256=sha(path),
        primary_issue_sha256=sha(HERE/'issue.json'),alternate_weather_receipt_sha256=sha(w/'receipt.json'),
        no_outcomes_read_to_generate_alternative=True,primary_label_retrieval_started=True,
        primary_target_join_completed=False,analytic_outcomes_opened_before_commit=False,
        changed_weather_rows=int(diff.sum()),feature_code_sha256=sha(__import__('pathlib').Path(__file__))),indent=2)+'\n')
    print('Wording forecasts committed',diff.sum(),flush=True)
if __name__=='__main__':main()
