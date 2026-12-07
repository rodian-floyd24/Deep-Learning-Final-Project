"""Issue every forecast on a single frozen claim roster before downloading any payment."""
from pathlib import Path
import json
from datetime import datetime,timezone
import sys
import hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parent
sys.path.insert(0,str(ROOT))
from claim_rule.model import apply
from rule.severity_gate import predict

def read(p):
    return json.loads(p.read_text())

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    source=read(ROOT/'source/receipt.json')
    h=read(ROOT/'hybrid/baseline.json')
    weather=read(ROOT/'weather/receipt.json')
    claim=read(ROOT/'claim_rule/freeze.json')
    gate=read(ROOT/'rule/freeze.json')
    factor=read(PROJECT/'section4_storm_surge/model/freeze.json')['full_multiplier']
    assert gate['full_multiplier']==claim['factor']==factor==1.1377036499805193
    assert source['inputs_sha256']==h['input_sha256']==sha(ROOT/'source/claims.parquet')
    assert source['keys_sha256']==weather['source_keys_sha256']==sha(ROOT/'source/keys.csv')
    assert weather['status']=='PASS' and weather['county_forecasts_sha256']==sha(ROOT/'weather/county_forecasts.csv')
    assert h['output_sha256']==sha(ROOT/'hybrid/baseline.parquet') and h['observed_id_overlap']==0
    assert not source['outcome_amounts_downloaded'] and not h['outcome_columns_read']
    assert not claim['new_storm_data_read'] and not claim['data_2025_used']
    for key,digest in claim['source_sha256'].items():assert sha(PROJECT/key)==digest,key
    for key,digest in gate['sha256'].items():assert sha(PROJECT/key)==digest,key
    use=['id','storm','storm_name','yearOfLoss','county_fips','context_id','cutoff_utc','maturity_days','totalBuildingInsuranceCoverage','elevatedBuildingIndicator']
    raw=pd.read_parquet(ROOT/'source/claims.parquet',columns=use)
    hybrid=pd.read_parquet(ROOT/'hybrid/baseline.parquet',columns=['id','baseline'])
    w=pd.read_csv(ROOT/'weather/county_forecasts.csv',dtype={'county_fips':str})
    assert set(raw.context_id)==set(w.context_id) and w.context_id.is_unique
    assert set(raw.id)==set(hybrid.id) and len(raw)==len(hybrid)==source['eligible_claims']
    d=raw.merge(hybrid,on='id',validate='one_to_one').merge(w,on=['context_id','county_fips','cutoff_utc'],validate='many_to_one',how='left',indicator=True)
    assert len(d)==len(raw) and d._merge.eq('both').all()
    assert d.maturity_days.ge(730).all() and d.yearOfLoss.lt(2025).all()
    assert not set(d.storm).intersection(claim['fit_storms']+source['prior_storms'])
    yes=d.surge_ft.notna()
    clock=lambda c:pd.to_datetime(d.loc[yes,c],utc=True,format='mixed')
    assert (clock('issued_utc')+pd.Timedelta(hours=1)<=clock('available_utc')).all()
    assert clock('available_utc').lt(clock('cutoff_utc')).all()
    assert clock('issued_utc').gt(clock('cutoff_utc')-pd.Timedelta(days=1)).all()
    d['six_foot']=np.where(d.surge_ft.ge(6),d.baseline*factor,d.baseline)
    d['height_gate']=predict(d.baseline,d.surge_ft)
    results=apply(d,claim)
    d['claim_gate']=results.prediction
    d['claim_score']=results.score
    for arm in ['six_foot','height_gate','claim_gate']:
        assert np.all((d[arm]==d.baseline)|(d[arm]==d.baseline*factor))
        assert not np.any(d.surge_ft.fillna(-1).lt(6)&d[arm].ne(d.baseline))
    d=d.drop(columns=['_merge'])
    output=HERE/'issued.parquet'
    manifest=HERE/'issue.json'
    if manifest.exists():
        assert read(manifest)['issued_sha256']==sha(output) and d.equals(pd.read_parquet(output));return
    assert not (ROOT/'source/payments.parquet').exists()
    assert not (ROOT/'source/payments').exists()
    temp=output.with_suffix('.partial');d.to_parquet(temp,index=False);temp.replace(output)
    files=[ROOT/name for name in ['protocol.json','source/receipt.json','source/payments.py','hybrid/baseline.json','weather/receipt.json','rule/freeze.json','claim_rule/freeze.json','evaluation/issue.py','evaluation/score.py']]
    manifest.write_text(json.dumps(dict(issued_utc=datetime.now(timezone.utc).isoformat(),issued_sha256=sha(output),
        feature_only=True,claims=len(d),new_storms=sorted(d.storm.unique()),input_sha256={str(p.relative_to(PROJECT)):sha(p) for p in files}),indent=2)+'\n')
    print(d.assign(six=d.six_foot.gt(d.baseline),nine=d.height_gate.gt(d.baseline),selected=d.claim_gate.gt(d.baseline)).groupby('storm_name').agg(n=('id','size'),six=('six','sum'),nine=('nine','sum'),selected=('selected','sum')).to_string(),flush=True)

if __name__=='__main__':main()
