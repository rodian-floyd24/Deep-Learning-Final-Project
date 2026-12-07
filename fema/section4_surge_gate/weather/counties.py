"""Commit intake-available upper and lower bounds for all eligible county and date combinations."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
import hashlib
from datetime import datetime, timezone,timedelta

HERE=Path(__file__).resolve().parent
PUB=HERE/'published'; GEO=HERE.parent/'geography';SRC=HERE.parent/'source'
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clock(v):return datetime.fromisoformat(v.replace('Z','+00:00'))
def run():
    case_receipt=json.loads((SRC/'receipt.json').read_text())
    weather=json.loads((PUB/'receipt.json').read_text())
    geo=json.loads((GEO/'mapping_receipt.json').read_text())
    assert weather['source_calendar_sha256']==sha(SRC/'keys.csv')
    assert weather['status']=='PASS'
    assert all(sha(PUB/name)==sig for name,sig in weather['release_sha256'].items())
    assert geo['sha256']['matches.csv']==sha(GEO/'matches.csv')
    assert geo['sha256']['segments.csv']==sha(PUB/'segments.csv')
    local=defaultdict(list)
    for r in read(GEO/'matches.csv'):
        local[r['advisory_id'],r['county_fips']].append(r)
    active=defaultdict(list)
    for r in read(PUB/'active_forecasts.csv'):
        assert clock(r['cutoff_utc'])-timedelta(days=1)<clock(r['issued_utc'])
        assert clock(r['issued_utc'])+timedelta(hours=1)==clock(r['available_utc'])<clock(r['cutoff_utc'])
        active[r['cutoff_utc']].append(r)
    keys=read(SRC/'keys.csv')
    assert len({x['context_id'] for x in keys})==len(keys)
    out=[];ties=0
    for k in keys:
        options=[]
        for a in active[k['cutoff_utc']]:
            for r in local[a['advisory_id'],k['county_fips']]:
                options.append((float(r['upper_ft']),a['advisory_id'],r['segment'],float(r['lower_ft']),a,r))
        # Earlier study's upper-bound sort, then bulletin ID and original segment alphabetically.
        options.sort(key=lambda v:(-v[0],v[1],v[2]))
        row=dict(k,surge_ft='',lower_ft='',segment='',advisory_id='',issued_utc='',available_utc='',source_url='',county_evidence='',active_systems=len(active[k['cutoff_utc']]),numeric_candidate_ranges=len(options),support='No active bulletin' if not active[k['cutoff_utc']] else 'No verified local range')
        if options:
            hi,aid,seg,lo,a,r=options[0]
            assert 0<=lo<=hi
            ties+=int(any(x[0]==hi and x[3]!=lo for x in options[1:]))
            row.update(surge_ft=hi,lower_ft=lo,segment=seg,advisory_id=aid,issued_utc=a['issued_utc'],available_utc=a['available_utc'],source_url=a['source_url'],county_evidence=r['evidence'],support='Verified local range')
        out.append(row)
    destination=HERE/'county_forecasts.csv'
    tmp=destination.with_suffix('.partial')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    tmp.replace(destination)
    proof=dict(status='PASS',source_keys_sha256=sha(SRC/'keys.csv'),county_forecasts_sha256=sha(destination),
        cutoff_dates=len({r['cutoff_utc'] for r in keys}),county_cutoffs=len(keys),
        supports=dict(Counter(r['support'] for r in out)),equal_high_different_lower_ties=ties,
        active_source_eligibility='latest per active Atlantic cyclone, retained on date only, with strict buffer',
        geography='2015 Census county polygons and 2016 Census area hydrography. Direct tidal-water polygon or documented shoreline crosses county; open-coast beach/parish point strictly inside stated stretch.',
        lower_bound_tie_policy='use lower bound of the highest upper-bound row, ordered by bulletin and segment in case of tied upper bounds',
        publish_receipt_sha256=sha(PUB/'receipt.json'),geography_receipt_sha256=sha(GEO/'mapping_receipt.json'),
        script_sha256=sha(Path(__file__)),created_utc=datetime.now(timezone.utc).isoformat())
    (HERE/'receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))
if __name__=='__main__':run()
