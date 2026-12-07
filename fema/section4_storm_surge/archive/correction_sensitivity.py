"""Outcome-free reconciliation of the one superseding bulletin with a >1-hour clock difference."""
from pathlib import Path
import csv
import gzip
import json
import sys
from datetime import datetime,timedelta
from collections import Counter
from bs4 import BeautifulSoup
import pyarrow.parquet as pq
from process import parse_ranges,HERE,h
sys.path.insert(0,str(HERE.parent/'geography'))
from map_segments import match

def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def main():
    records=[r for r in readcsv(HERE/'active_forecasts.csv') if r['status']=='unverified_clock_difference']
    assert len(records)==1
    r=records[0]; raw=(HERE/r['raw_path']).read_bytes()
    assert h(raw)==r['sha256'] and b'242226 CCB' in raw[:30] and b'Corrected summary of watches and warnings' in raw
    first=datetime.fromisoformat(r['printed_utc']);transmit=datetime.fromisoformat(r['wmo_utc']);cut=datetime.fromisoformat(r['cutoff_utc'])
    assert first<transmit and transmit+timedelta(hours=1)<cut
    html=gzip.decompress((HERE/r['nhc_html_path']).read_bytes())
    txt=BeautifulSoup(html,'html.parser').find('pre').get_text()
    regions,status=parse_ranges(raw.decode())
    assert regions and parse_ranges(txt)==(regions,status)
    gauge={}
    for segment,low,high in regions:
        counties,_=match(segment)
        for f in counties:
            if high>gauge.get(f,(None,0,None))[1]:gauge[f]=(low,high,segment)
    orig=readcsv(HERE.parent/'inputs/county_cutoff_forecasts.csv')
    original=[x for x in orig if x['cutoff_utc']==r['cutoff_utc']]
    counts=Counter(pq.read_table(HERE.parent/'inputs/test_features.parquet',columns=['context_id']).column(0).to_pylist())
    out=[]
    for v in original:
        f=v['county_fips'];lo,hi,label=gauge.get(f,('','',''))
        assert not v['surge_ft']
        out.append(dict(context_id=v['context_id'],county_fips=f,cutoff_utc=v['cutoff_utc'],primary_surge_ft=v['surge_ft'],
            surge_ft=hi,lower_ft=lo,upper_ft=hi,segment=label,source_advisory=r['advisory_id'],issued_utc=r['issued_utc'],available_utc=r['available_utc'],
            test_claims=counts[v['context_id']],alternative_triggers=int(bool(hi) and hi>=6)))
    with (HERE/'helene_correction_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    audit=dict(status='PASS',status_primary=r['status'],cutoff_utc=r['cutoff_utc'],advisory_id=r['advisory_id'],issued_corrected_wmo_utc=r['wmo_utc'],printed_original_utc=r['printed_utc'],
        eligible_by_utc=r['available_utc'],verified_range_rows=len(regions),candidate_claims=sum(x['test_claims'] for x in out),
        newly_triggered_claims=sum(x['test_claims']*x['alternative_triggers'] for x in out),feature_only=True,
        correction_note='Correction to summary of watches and warnings. Source clocks differ by 86 minutes; its actual 22:26 UTC transmission and one-hour buffer precede midnight. Both original sources attest the numerical ranges.')
    (HERE/'helene_correction_receipt.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
if __name__=='__main__':main()
