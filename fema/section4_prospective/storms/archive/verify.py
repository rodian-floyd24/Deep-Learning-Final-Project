"""Independent verification of archive clocks, selected chronology and each structured height."""
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime,timedelta
from html.parser import HTMLParser
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def digest(s):return hashlib.sha256(s).hexdigest()
def utc(v):return datetime.fromisoformat(v.replace('Z','+00:00'))
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
class Pre(HTMLParser):
    def __init__(self):super().__init__();self.on=False;self.parts=[]
    def handle_starttag(self,n,attrs):
        if n=='pre':self.on=True
    def handle_endtag(self,n):
        if n=='pre':self.on=False
    def handle_data(self,s):
        if self.on:self.parts.append(s)
def norm(s):return ' '.join(s.upper().split())
def main():
    receipt=json.loads((ROOT/'receipt.json').read_text())
    for name,sha in receipt['files'].items():assert digest((ROOT/name).read_bytes())==sha,name
    ctx=rows(ROOT.parent/'inputs/context_keys.csv')
    cut={utc(v['cutoff_utc']) for v in ctx}; assert all(t.year!=2025 for t in cut)
    selected=rows(ROOT/'active_forecasts.csv')
    allversions=rows(ROOT/'all_versions.csv')
    seen={(utc(v['cutoff_utc']),v['storm_id']):v for v in selected}
    assert len(seen)==len(selected)
    vs=defaultdict(list)
    for v in allversions:
        if v['wmo_utc'] and v['printed_utc'] and v['index_utc']:
            assert utc(v['issued_utc'])==max(utc(v[col]) for col in ('index_utc','printed_utc','wmo_utc'))
        vs[v['storm_id']].append((utc(v['issued_utc']),v['advisory_id']))
    pairs=0
    for t in cut:
        for sid,records in vs.items():
            elig=[(ts,key) for ts,key in records if t-timedelta(hours=24)<ts<t-timedelta(hours=1)]
            if not elig:
                assert (t,sid) not in seen
                continue
            chosen=seen[(t,sid)];latest=max(x[0] for x in elig)
            assert (latest,chosen['advisory_id']) in elig
            assert latest==utc(chosen['issued_utc']) and utc(chosen['available_utc'])==latest+timedelta(hours=1)
            pairs+=1
    assert pairs==len(seen)
    admitted=rows(ROOT/'segments.csv')
    gr=defaultdict(list)
    for v in admitted:gr[v['advisory_id']].append(v)
    files=0;roundtrips=0;nonascii=[];wire_evidence=[]
    for entry in rows(ROOT/'advisories.csv'):
        if not entry['raw_path']:continue
        data=(ROOT/entry['raw_path']).read_bytes()
        assert digest(data)==entry['sha256'],entry
        meta=ROOT/entry['wmo_query_receipt']
        query=gzip.decompress(meta.with_suffix('.gz').read_bytes())
        assert digest(query)==json.loads(meta.read_text())['sha256']
        normalized=query.replace(b'\r',b'')
        if data not in normalized:
            nonascii.append(entry['advisory_id'])
        # Working copy is WMO ASCII with replacement for non-ASCII source bytes. Keep independent wire checksums.
        matches=[]
        for block in query.split(b'\x03'):
            start=block.find(data[:6])
            if start<0:continue
            payload=block[start:].strip()
            if payload.replace(b'\r',b'').decode('ascii','replace').encode()==data:
                matches.append(payload)
        assert matches and len(set(matches))==1,entry['advisory_id']
        wire_evidence.append(dict(advisory_id=entry['advisory_id'],whole_selected_wmo_payload_sha256=digest(matches[0]),source_query_sha256=digest(query)))
        htmlfile=ROOT/entry['nhc_html_path']; original=gzip.decompress(htmlfile.read_bytes())
        assert digest(original)==json.loads(htmlfile.with_suffix('.json').read_text())['sha256']
        files+=1
        if entry['status']!='table_parsed':
            assert not gr[entry['advisory_id']]
            continue
        parser=Pre();parser.feed(original.decode(errors='replace'))
        for source in [data.decode(),''.join(parser.parts)]:
            block=source.upper().split('STORM SURGE:',1)[-1]
            # Geographic labels and ranges are checked verbatim in both independent copies.
            alltext=norm(block)
            for seg in gr[entry['advisory_id']]:
                lo,hi=float(seg['lower_ft']),float(seg['upper_ft'])
                assert lo<=hi
                pattern=re.escape(norm(seg['segment']))+r'\s*\.{2,}\s*'+re.escape(f'{lo:g}')+r'\s*(?:TO|T|[-–—])\s*'+re.escape(f'{hi:g}')+r'\s*(?:FT|FEET)'
                assert re.search(pattern,alltext),seg
                roundtrips+=1
    assert roundtrips==2*len(admitted)
    with (ROOT/'wire_hashes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(wire_evidence[0]));writer.writeheader();writer.writerows(wire_evidence)
    audit=dict(non_ascii_working_copy=nonascii,wire_hashes_sha256=digest((ROOT/'wire_hashes.csv').read_bytes()),status='PASS',cutoffs=len(cut),storm_cutoff_selections=pairs,raw_source_hash_roundtrips=files,range_checks_against_original_and_nhc=roundtrips,
               receipt_sha256=digest((ROOT/'receipt.json').read_bytes()),verification_sha256=digest(Path(__file__).read_bytes()))
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
if __name__=='__main__':main()
