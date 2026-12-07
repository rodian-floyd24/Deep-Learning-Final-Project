"""Parse time-stamped Atlantic public advisories and their prospective above-ground water-height ranges."""
import gzip
import json
import re
from datetime import datetime as dt, timedelta, timezone
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from acquire import HERE, cutoffs, h

UTC=timezone.utc
ZONES={'AST':-4,'EDT':-4,'EST':-5,'CDT':-5,'CST':-6,'ADT':-3,'GMT':0,'UTC':0,'CVT':-1}
DATE=re.compile(r'^\s*(\d{1,2}):?(\d{2})\s*(AM|PM)?\s+(AST|EDT|EST|CDT|CST|ADT|GMT|UTC|CVT)\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Za-z]{3})\s+(\d{1,2}),?\s+(\d{4})\b',re.I|re.M)
WMO=re.compile(r'^\s*(WT(?:NT|PA)\d{2})\s+(\w{4})\s+(\d{2})(\d{2})(\d{2})(?:\s+((?:CC|RR|AA)[A-Z]))?\s*$',re.M)
ADNO=re.compile(r'Advisory\s+Number\s+(\d+)([a-z]?)\b',re.I)
INTRO=re.compile(r'(?:following\s+heights?\s+above\s+(?:ground|normally\s+dry\s+ground)|following\s+levels?\s+above\s+ground).{0,200}?high\s+tide\s*(?:\.{2,}|:|\.)',re.I|re.S)
# The heading ending and range delimiter mark explicit forecasts. 'Including Foo...2 to 4' is valid.
RANGE=re.compile(r'(?P<region>.+?)\s*\.{2,}\s*(?P<low>\d+(?:\.\d+)?)\s*(?:[-–—]|to|t)\s*(?P<high>\d+(?:\.\d+)?)\s*(?:ft\.?|feet)\s*$',re.I)
def clean(s):return ' '.join(s.replace('\r','').split())
def clock(s):
    m=DATE.search(s[:1100].replace('Sep 022019','Sep 02 2019').replace('SEP 022019','SEP 02 2019'))
    if not m:return None
    hour,minute,ap,z,month,day,year=m.groups()
    hr=int(hour)
    if ap:hr=hr%12+12*(ap.upper()=='PM')
    if not 0<=hr<24:return None
    return dt.strptime(f'{month} {day} {year}','%b %d %Y').replace(hour=hr,minute=int(minute),tzinfo=timezone(timedelta(hours=ZONES[z.upper()]))).astimezone(UTC)

def parse_ranges(text):
    # Process the operational HAZARDS section, not the preceding watches, summary, or later wind/rain sections.
    matched=re.search(r'^STORM\s+SURGE\s*(?::|\.{2,})\s*(.+?)(?=^\s*(?:WIND|RAINFALL|TORNADOES|SURF|NEXT ADVISORY|HAZARDS AFFECTING LAND|LANDSLIDES)\s*(?::|\.{2,}|\n)|\Z)',text,re.M|re.S|re.I)
    if not matched:return [],'no_storm_surge_section'
    section=matched[1]
    m=INTRO.search(section)
    if not m:return [],'no_explicit_above_ground_table'
    rest=section[m.end():].lstrip(' \n\r')
    forecast=re.split(r'\n[ \t]*\n',rest,maxsplit=1)[0]
    records=[]; pending=''
    for line in forecast.splitlines():
        pending=clean((pending+' '+line.strip().lstrip('* ')))
        match=RANGE.fullmatch(pending)
        if match:
            label,lo,hi=match.group('region','low','high')
            if re.search(r'\.\.+\s*\d',label) or len(label)>250 or float(lo)>float(hi):return [],'unresolved_range_format'
            records.append((label,float(lo),float(hi)))
            pending=''
    if pending:
        return records, 'partially_unresolved_range_format'
    return records,'table_parsed' if records else 'unresolved_range_format'

def afos_records():
    rows=[]; unknown=[]
    for p in sorted((HERE/'afos').glob('*.gz')):
        for raw in gzip.decompress(p.read_bytes()).split(b'\x03'):
            if len(raw.strip())<400:continue
            s=raw.decode('ascii','replace').replace('\r','').strip()
            body=clock(s); w=WMO.search(s[:250]); sid=re.search(r'\b(AL\d{6})\b',s[:650],re.I); adv=ADNO.search(s[:450])
            if adv is None and 'WTNT34 KWNH 020545' in s[:120] and 'POST-TROPICAL CYCLONE HARVEY ADVISORY NUMBER ...CORRECTED' in s[:350]:
                # Immediately preceding and succeeding wire transmissions for this printed issue
                # are both numbered 51. All three versions are retained with their actual clocks.
                adv=ADNO.search('Advisory Number 51')
            if not (w and body and sid and adv):
                unknown.append((p.name,repr(s[:390])))
                continue
            d,hh,mm=map(int,w.group(3,4,5))
            pool=[body+timedelta(days=k) for k in (-2,-1,0,1,2) if (body+timedelta(days=k)).day==d]
            if len(pool)!=1:unknown.append((p.name,repr(s[:450])));continue
            wm=pool[0].replace(hour=hh,minute=mm,second=0)
            storm=sid[1].upper();i,suffix=adv.groups()
            stem=storm.lower()+'.public'+('_'+suffix.lower() if suffix else '')+f'.{int(i):03d}'
            # Restrict to WMO forecast messages, preserve later amendments with separate issue clocks.
            start=s[s.index(w.group(1)):].strip()
            sha=h(start.encode()); version=stem+'_'+wm.strftime('%Y%m%dT%H%M')+'_'+sha[:12]
            rows.append(dict(storm_id=storm,stem=stem,advisory_id=version,printed_utc=body,wmo_utc=wm,wmo=w.group(1),issuing_office=w.group(2),
                        correction=w.group(6) or '',raw_text=s,sha256=sha,query_path=str(p.relative_to(HERE))))
    df=pd.DataFrame(rows).drop_duplicates('advisory_id')
    return df,unknown

def demo():
    df,unknown=afos_records();df['time']=df[['printed_utc','wmo_utc']].max(axis=1)
    ss=[]
    for ck in cutoffs():
        sub=df[df.time.gt(ck-timedelta(hours=24)) & df.time.lt(ck-timedelta(hours=1))]
        for _,g in sub.groupby('storm_id'):
            for row in g[g.time==g.time.max()].itertuples():
                vals,status=parse_ranges(row.raw_text)
                ss.extend([(row.storm_id,row.advisory_id,line,lo,hi) for line,lo,hi in vals])
    result=pd.DataFrame(ss,columns=['storm_id','advisory_id','segment','lower_ft','upper_ft']).drop_duplicates()
    result.to_csv(HERE/'candidate_segments.csv',index=False)
    print('preliminary',len(result),result.segment.nunique(),'unique labels', 'missing clocks',len(unknown),flush=True)
    (HERE/'wmo_parse_log.txt').write_text('\n'.join(str(v) for v in unknown))
if __name__=='__main__':
    demo()
