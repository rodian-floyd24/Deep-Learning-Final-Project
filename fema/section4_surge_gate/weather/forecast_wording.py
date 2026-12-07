"""Add dual-source forecast tables that give explicit above-ground heights without the tide boilerplate."""
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from bs4 import BeautifulSoup

HERE=Path(__file__).resolve().parent
OUT=HERE/'wording'
GEO=HERE.parent/'geography'
SRC=HERE.parent/'source'
sys.path.insert(0,str(GEO))
import match

def read(p):return list(csv.DictReader(p.open()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def norm(s):return ' '.join(s.lower().split())
def parse(text):
    text=text.replace('\r','')
    m=re.search(r'^STORM\s+SURGE:\s*(.+?)(?=^\s*(?:WIND|RAINFALL|TORNADOES|SURF|NEXT ADVISORY)\s*(?::|\n)|\Z)',text,re.M|re.S|re.I)
    if not m:return []
    intro=re.search(r'(?:has\s+the\s+potential\s+to\s+reach|could\s+reach|may\s+reach)\s+the\s+following\s+heights\s+above\s+ground\s*\.{3}\s*',m[1],re.I)
    if not intro:return []
    paragraph=m[1][intro.end():].split('\n\n',1)[0].strip()
    para=re.sub(r', with locally higher\s+amounts in the Neuse, Pamlico, Pungo, and Bay Rivers','',paragraph,flags=re.I)
    rows=[]
    for line in para.splitlines():
        mt=re.fullmatch(r'\s*(.+?)\.{2,}\s*([0-9.]+)\s*(?:-|to)\s*([0-9.]+)\s*ft\s*',line,re.I)
        if not mt:raise ValueError(line)
        r=mt.groups()
        rows.append((r[0],float(r[1]),float(r[2])))
    return rows

def main():
    OUT.mkdir(exist_ok=True)
    src=HERE/'published'
    old=read(src/'segments.csv')
    new=[]
    for a in read(src/'advisories.csv'):
        if a['status']!='no_explicit_above_ground_table':continue
        nhc=BeautifulSoup(gzip.decompress((HERE/'archive'/a['nhc_html_path']).read_bytes()),'html.parser').select_one('pre').get_text()
        wmo=(HERE/'archive'/a['raw_path']).read_text()
        first=parse(wmo);second=parse(nhc);assert first==second
        for segment,lo,hi in first:
            assert lo<=hi and 0<=lo
            new.append(dict(advisory_id=a['advisory_id'],storm_id=a['storm_id'],issued_utc=a['issued_utc'],segment=segment,lower_ft=lo,upper_ft=hi,source_url=a['source_url']))
    assert len(new)==9 and len({r['advisory_id'] for r in new})==2
    write(OUT/'additional_segments.csv',new)
    # Use identical coastal and waterbody sources and matching policy as the original release.
    oldhere,oldpub=match.HERE,match.PUB
    import tempfile,shutil
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp);match.HERE=temp;match.PUB=temp
        for name in ['coast_audit.json','water_receipt.json','waterbodies.csv','verified_coast.csv']:
            shutil.copy(GEO/name,temp/name)
        write(temp/'segments.csv',new);match.main()
        extra=read(temp/'matches.csv');write(OUT/'additional_matches.csv',extra)
    match.HERE,match.PUB=oldhere,oldpub
    active=read(src/'active_forecasts.csv')
    date={r['advisory_id']:r for r in active}
    primary=read(HERE/'county_forecasts.csv')
    options=defaultdict(list)
    for r in extra:
        adv=date[r['advisory_id']]
        options[r['county_fips'],adv['cutoff_utc']].append((float(r['upper_ft']),r['advisory_id'],r['segment'],r,adv))
    for row in primary:
        alts=options[row['county_fips'],row['cutoff_utc']]
        if not alts:continue
        assert not row['surge_ft']
        alts.sort(key=lambda a:(-a[0],a[1],a[2]))
        hi,aid,seg,r,a=alts[0]
        row.update(surge_ft=hi,lower_ft=r['lower_ft'],segment=seg,advisory_id=aid,issued_utc=a['issued_utc'],available_utc=a['available_utc'],source_url=a['source_url'],county_evidence=r['evidence'],numeric_candidate_ranges=len(alts),support='Verified local range')
    write(OUT/'county_forecasts.csv',primary)
    with (OUT/'receipt.json').open('w') as f:json.dump(dict(status='PASS',sensitivity='allow explicitly prospective numerical heights above ground when high-tide wording absent',additional_bulletins=2,additional_segments=9,scope='All dual-source actual-cutoff bulletins excluded by original intro pattern reviewed; three unrelated advisories use height above normal tide, six others no measured eligible ranges. Florence #58 extra locally-higher estuary statement is unquantified and cannot extend the open-coast number to additional counties.',county_forecasts_sha256=sha(OUT/'county_forecasts.csv'),primary_sha256=sha(HERE/'county_forecasts.csv'),source_keys_sha256=sha(SRC/'keys.csv'),verification_script_sha256=sha(Path(__file__)),created_utc=datetime.now(timezone.utc).isoformat()),f,indent=2)
if __name__=='__main__':main()
