"""Post-score algebra describing rescalings of the same increases; no fitted or selected weights."""
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
path=HERE/'comparison/paired_fresh.parquet'
receipt=json.loads((HERE/'comparison/receipt.json').read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['outputs'][path.name]
rows=pq.read_table(path,columns=['baseline','adjusted','observed']).to_pylist()
delta=[r['adjusted']-r['baseline'] for r in rows]
linear=2*math.fsum(d*(r['baseline']-r['observed']) for d,r in zip(delta,rows,strict=True))
quadratic=math.fsum(d*d for d in delta)
sse_change=math.fsum((r['adjusted']-r['observed'])**2-(r['baseline']-r['observed'])**2 for r in rows)
assert math.isclose(linear+quadratic,sse_change,rel_tol=1e-12,abs_tol=.01)
m=json.loads((HERE/'comparison/results.json').read_text())['summary']
assert math.isclose(sse_change,m['sse_change'],rel_tol=1e-12,abs_tol=.01)
case='all positive multiples worsen RMSE' if linear>=0 and quadratic>0 else 'see coefficients'
doc=dict(analysis='Post-score interpretation of the frozen upward increments. No new forecasts selected or fitted.',
         formula='SSE(b+t*d)-SSE(b)=linear*t+quadratic*t^2, with d=adjusted-baseline and t=1 at the tested forecast.',
         n=len(rows),linear=linear,quadratic=quadratic,observed_sse_change=sse_change,
         inference_about_this_direction_only=case,paired_sha256=receipt['outputs'][path.name])
out=HERE/'audit/direction.json'
out.write_text(json.dumps(doc,indent=2)+'\n')
print(json.dumps(doc))
