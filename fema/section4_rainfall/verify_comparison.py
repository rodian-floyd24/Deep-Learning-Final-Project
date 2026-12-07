"""Recalculate the published metrics from the saved paired table without re-opening the source target."""
import csv
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
FINAL=HERE/'comparison'


def digest(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def close(value,recorded,context):
    if not math.isclose(value,float(recorded),rel_tol=1e-12,abs_tol=1e-7):
        raise ValueError(f'{context}: {value} differs from {recorded}')


def main():
    receipt=json.loads((FINAL/'receipt.json').read_text())
    state=json.loads((HERE/'scoring_state.json').read_text())
    assert state['status']=='complete' and state['receipt_sha256']==digest(FINAL/'receipt.json')
    for name,h in receipt['outputs'].items():
        if digest(FINAL/name)!=h: raise ValueError('Output digest mismatch in '+name)
    claims=pq.read_table(FINAL/'paired_fresh.parquet').to_pydict()
    weather=pq.read_table(HERE/'rain/claims_fresh.parquet',columns=['id','rain_eligible']).to_pydict()
    assert claims['id']==[i for i,keep in zip(weather['id'],weather['rain_eligible'],strict=True) if keep]
    actual=claims['observed']
    n=len(actual)
    assert n==len(set(claims['id']))==receipt['fresh_n']
    total=math.fsum(actual); mean=total/n
    centered=math.fsum((a-mean)**2 for a in actual)
    with (FINAL/'fresh_metrics.csv').open() as stream: reference=list(csv.DictReader(stream))
    assert len(reference)==12
    rmse={};mae={}
    for row in reference:
        key=(row['model'],row['arm'])
        forecasts=claims['_'.join(key)]
        errors=[v-a for a,v in zip(actual,forecasts,strict=True)]
        sq=math.fsum(e*e for e in errors)
        ab=math.fsum(abs(e) for e in errors)/n
        rms=math.sqrt(sq/n)
        pred=math.fsum(forecasts)
        values=dict(n=n,rmse=rms,mae=ab,r2=1-sq/centered,bias=math.fsum(errors)/n,
                    observed_total=total,predicted_total=pred,predicted_to_observed=pred/total,sse=sq,
                    under_n=sum(e<0 for e in errors))
        for field,value in values.items():close(value,row[field],f'{key} {field}')
        rmse[key]=rms;mae[key]=ab
    for row in reference:
        model,arm=row['model'],row['arm']
        base=rmse[model,'none']
        close(base-rmse[model,arm],row['rmse_gain_vs_no_rain'],(model,arm))
        close(100*(base-rmse[model,arm])/base,row['rmse_gain_pct_vs_no_rain'],(model,arm))
        close(mae[model,'none']-mae[model,arm],row['mae_gain_vs_no_rain'],(model,arm))
    doc={'status':'PASS','rows':n,'published_forecast_vectors_recomputed':len(reference),
         'method':'Python math.fsum on paired observations and predictions, with eligible-ID and output hash verification',
         'comparison_receipt_sha256':digest(FINAL/'receipt.json'),'paired_sha256':digest(FINAL/'paired_fresh.parquet')}
    (HERE/'audit'/'fresh_scores.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps(doc))


if __name__=='__main__':main()
