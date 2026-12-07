"""Separate placement of forecast dollars from total amount on immutable scored pairs."""
import csv
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
COMP=HERE.parent/'comparison'
receipt=json.loads((COMP/'receipt.json').read_text())
rows=[]
for year in [2026,2025]:
    p=COMP/f'paired_{year}.parquet'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['outputs'][p.name]
    a=pq.read_table(p,columns=['baseline','adjusted','observed']).to_pydict()
    b,a2,y=a['baseline'],a['adjusted'],a['observed']
    s=math.fsum(a2)/math.fsum(b)
    same=[s*v for v in b]
    assert abs(math.fsum(same)-math.fsum(a2))<1e-5
    def rms(p):
        return math.sqrt(math.fsum((v-w)**2 for v,w in zip(p,y,strict=True))/len(y))
    rows.append(dict(year=year,n=len(y),scale=s,same_total=math.fsum(a2),
                     proportional_rmse=rms(same),retargeted_rmse=rms(a2),
                     retargeted_rmse_gain_at_same_total=rms(same)-rms(a2)))
with (HERE/'allocation.csv').open('w',newline='') as out:
    w=csv.DictWriter(out,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(rows)
