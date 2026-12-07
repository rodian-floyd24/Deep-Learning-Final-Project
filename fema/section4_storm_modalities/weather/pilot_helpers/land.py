"""Match original NWS Tampa Bay land-forecast narratives to outcome-free county/date keys."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UTC = timezone.utc
TBW_COUNTIES = {'12057', '12103', '12101', '12081', '12115'}
SERVICE = 'https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
WMO = re.compile(r'^FXUS62\s+KTBW\s+(\d{2})(\d{2})(\d{2})(?:\s+([A-Z]{3}))?[ \t]*$', re.M)
PRINT_TIME = re.compile(r'^\s*(\d{1,2}):?(\d{2})\s*(AM|PM)\s*(EST|EDT)\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(\w{3})\s+(\d{1,2}),?\s+(\d{4})[ \t]*$', re.I|re.M)
KEEP = ('short term','long term','near term','update','discussion','synopsis','hydrology','coastal flooding','coastal flood','beaches','overview','mid/long term','mid term/long term','mid term',
        'prev discussion','previous discussion','for the morning update','for the evening update',
        'for the afternoon update','morning update','afternoon update','evening update')
SECTION = re.compile(r'^\.*([A-Za-z][\w /&()-]*?)(?:\.{2,}|\s+/issued\b)(.*)$',re.I)
WORDS = re.compile(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def iso(value):
    return value.isoformat().replace('+00:00','Z')


def land_text(lines):
    pieces=[]
    enabled=False
    for line in lines:
        stripped=line.strip()
        if stripped in ('&&','$$'):
            enabled=False
            pieces.append('')
            continue
        heading=SECTION.match(stripped)
        label=' '.join(heading[1].lower().split()) if heading else ''
        starts=lambda name: label==name or label.startswith(name+' ') or label.startswith(name+'(')
        land=any(starts(name) for name in KEEP)
        other=any(starts(name) for name in ('aviation','marine','fire weather','climate','preliminary point temps/pops',
                                            'tbw watches/warnings/advisories'))
        if heading and (land or other or stripped.startswith('.')):
            enabled=land
            pieces.append('')
            if enabled and heading[2].strip() and 'issued' not in heading.group(0).lower().split('...')[0] and not heading[2].strip().lower().startswith(('/','issued')):
                pieces.append(heading[2].strip())
            continue
        if enabled:
            pieces.append(stripped)
    # Preserve paragraphs; remove line wrapping and AWIPS transport/control characters.
    paragraphs=re.split(r'\n\s*\n', '\n'.join(pieces))
    return '\n\n'.join(' '.join(p.split()) for p in paragraphs if p.strip()).strip()+'\n'


def parse_original(block):
    raw=block.decode('ascii',errors='replace').replace('\r','')
    w=WMO.search(raw[:220]); printed=PRINT_TIME.search(raw[:650])
    if not w or w[4] or not printed or not re.search(r'^AFDTBW\s*$',raw[:240],re.M):
        return None
    if re.search(r'\b(?:CORRECT(?:ED|ION)|RESENT|RETRANSMISSION)\b',raw[:printed.end()], re.I):
        return None
    hh,minute,ampm,abbr,month,day,year=printed.groups()
    base=datetime.strptime(f'{month} {day} {year}', '%b %d %Y')
    body=base.replace(hour=int(hh)%12+(12 if ampm.upper()=='PM' else 0),minute=int(minute),
                      tzinfo=ZoneInfo('America/New_York'))
    if body.tzname()!=abbr.upper():
        return None
    body=body.astimezone(UTC)
    days=[(body+timedelta(days=i)) for i in (-1,0,1) if (body+timedelta(days=i)).day==int(w[1])]
    if len(days)!=1:
        return None
    wmo=days[0].replace(hour=int(w[2]),minute=int(w[3]),second=0,microsecond=0)
    if abs((wmo-body).total_seconds())>3600:
        return None
    narrative=land_text(raw[printed.end():].splitlines())
    words=len(WORDS.findall(narrative))
    if words<40:
        return None
    # The IEM product identifier is generated from the WMO issue time.
    product=f'{wmo:%Y%m%d%H%M}-KTBW-FXUS62-AFDTBW'
    return dict(document_id=product, wmo=wmo, body=body, issue=max(wmo,body), words=words,
                narrative=narrative, raw=block, raw_hash=sha(block))


def download(anchor):
    path=HERE/'archives'/f'AFDTBW-{anchor:%Y%m%dT%H%MZ}.txt.gz'
    note=path.with_suffix('.json')
    if path.exists() and note.exists():
        raw=gzip.decompress(path.read_bytes())
        if sha(raw)!=json.loads(note.read_text())['sha256']:
            raise ValueError(f'Cached source changed: {path}')
        return raw
    query=dict(pil='AFDTBW',sdate=(anchor-timedelta(hours=25)).strftime('%Y-%m-%dT%H:%MZ'),
               edate=(anchor+timedelta(minutes=1)).strftime('%Y-%m-%dT%H:%MZ'),limit=100,order='asc',fmt='text')
    for attempt in range(4):
        try:
            r=requests.get(SERVICE,params=query,timeout=45)
            r.raise_for_status()
            raw=r.content
            if b'<html' in raw[:200].lower() or raw.count(b'\x03')>=100:
                raise ValueError('Invalid or truncated archive response')
            break
        except (requests.RequestException,ValueError):
            if attempt==3: raise
            time.sleep(1+2*attempt)
    path.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
    note.write_text(json.dumps(dict(url=r.url,sha256=sha(raw),bytes=len(raw),downloaded=iso(datetime.now(UTC))),indent=2)+'\n')
    return raw


def main(keysfile):
    for name in ('archives','raw','clean'):
        (HERE/name).mkdir(parents=True,exist_ok=True)
    with keysfile.open() as f: contexts=list(csv.DictReader(f))
    anchors=sorted({datetime.fromisoformat(r['anchor_utc'].replace('Z','+00:00')) for r in contexts})
    with ThreadPoolExecutor(max_workers=3) as pool:
        raws=dict(zip(anchors,pool.map(download,anchors),strict=True))
    lookup={}
    for anchor, raw in raws.items():
        docs=[p for block in raw.split(b'\x03') if (p:=parse_original(block))]
        lookup[anchor]=[d for d in docs if anchor-timedelta(hours=24)<=d['issue']<=anchor]
    rows=[]
    for c in contexts:
        anchor=datetime.fromisoformat(c['anchor_utc'].replace('Z','+00:00'))
        cutoff=datetime.fromisoformat(c['intake_cutoff_utc'].replace('Z','+00:00'))
        assert c['county_fips'] in TBW_COUNTIES and anchor<cutoff
        eligible=[d for d in lookup[anchor] if d['issue']+timedelta(hours=1)<cutoff]
        row=dict(context_id=c['context_id'],split=c['split'],office='KTBW',anchor_utc=iso(anchor),
                 intake_cutoff_utc=iso(cutoff),text_available=0,reason='no_eligible_land_discussion',
                 document_id='',text_path='',source_path='',issue_utc='',available_by_utc='',
                 wmo_utc='',body_utc='',words=0,raw_sha256='',text_sha256='',source_url='')
        if eligible:
            latest=max(d['issue'] for d in eligible)
            selected={d['raw_hash']:d for d in eligible if d['issue']==latest}
            if len(selected)!=1:
                row['reason']='ambiguous_simultaneous_originals'
            else:
                d=next(iter(selected.values())); stem=d['document_id']
                for folder,content in [('clean',d['narrative'].encode()),('raw',d['raw'])]:
                    path=HERE/folder/(stem+'.txt')
                    if folder=='raw' and path.exists() and path.read_bytes()!=content:
                        raise ValueError(f'Conflicting document identity: {stem}')
                    path.write_bytes(content)
                row.update(text_available=1,reason='eligible',document_id=stem,text_path='text/clean/'+stem+'.txt',
                           source_path='text/raw/'+stem+'.txt',issue_utc=iso(latest),available_by_utc=iso(latest+timedelta(hours=1)),
                           wmo_utc=iso(d['wmo']),body_utc=iso(d['body']),words=d['words'],raw_sha256=d['raw_hash'],
                           text_sha256=sha(d['narrative'].encode()),source_url='https://mesonet.agron.iastate.edu/api/1/nwstext/'+stem)
        rows.append(row)
    assert len(rows)==len({r['context_id'] for r in rows})
    with (HERE/'context_text.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader();writer.writerows(rows)
    docs={r['document_id'] for r in rows if r['text_available']}
    info=dict(archive='KTBW AFDTBW Area Forecast Discussion, original',context_keys_sha256=sha(keysfile.read_bytes()),
              table_sha256=sha((HERE/'context_text.csv').read_bytes()),contexts=len(rows),matched=sum(r['text_available'] for r in rows),
              distinct_documents=len(docs),distinct_requested_dates=len(anchors),
              office_coverage='NWS Tampa Bay WFO (five pilot counties)',min_words=40,lookback_hours=24,
              rules='Latest qualifying uncoded-original land/forecast narrative with both issue clocks no later than the anchor and later clock +1h strictly earlier than the conservative intake boundary.')
    (HERE/'receipt.json').write_text(json.dumps(info,indent=2)+'\n'); print(json.dumps(info))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--keys',type=Path,default=ROOT/'context_keys.csv')
    main(ap.parse_args().keys)
