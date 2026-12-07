"""Crosswalk published surge segments to county shoreline reference points, without claim data."""
import argparse
import csv
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/'archive'

def digest(path):
    with path.open('rb') as inp: return hashlib.file_digest(inp,'sha256').hexdigest()

def norm(s):
    return ' '.join(s.casefold().replace('’',"'").replace("'",'').replace('.',' ').replace(',',' ').split())

ALIASES={
    'alabama/florida border':'al/fl border','florida-georgia line':'mouth of st marys river',
    'mouth of the st marys river':'mouth of st marys river','ana maria island':'anna maria island',
    'longboat key':'middle of longboat key','cape sable':'east cape sable','suwanee river':'suwannee river',
    'south santee':'south santee river','saint andrews bay':'saint andrew bay','wakulla/jefferson county':'wakulla/jefferson county line',
    'the ochlockonee river':'ochlockonee river','the savannah river':'savannah river','the south santee river':'south santee river',
    'elsewhere from the nc/va border':'nc/va border','surf city':'surf city',
    'sound side of the north carolina outer banks from ocracoke inlet':'ocracoke inlet',
    'coast of long island from fire island inlet':'fire island inlet',
}
STATES=r'\s+(?:fl|florida|ga|georgia|al|ms|la|nc|sc|north carolina|south carolina|va|de|ny|ct|nj|tx)$'
def endpoint(s):
    s=re.sub(STATES,'',s.strip())
    s=re.sub(r'^(north|south|east|west) of ','',s)
    return ALIASES.get(s,s)

BAYS={
    'tampa bay':('12057','12081','12103'),
    'charlotte harbor':('12015','12071'),
    'biscayne bay':('12086',),
    'pensacola bay':('12033','12113'),
    'choctawhatchee bay':('12091','12131'),
    'saint andrew bay':('12005',),'saint andrews bay':('12005',),'st andrew bay':('12005',),
    'florida bay':('12086','12087'),
    'florida keys':('12087',),
}
OUTSIDE_IDENTITIES={
 'mobile bay','lake pontchartrain','lake maurepas','lake borgne','vermilion bay','neuse and bay rivers',
 'pamlico and neuse rivers','pamlico and pungo rivers','north carolina sounds','albemarle sound',
 'galveston bay','hampton roads area','puerto rico and the u s virgin islands','sabine lake and calcasieu lake',
 'cape fear river','neuse rivers','pamlico river','pamlico sound','albemarle sounds','lake salvador','barbuda',
}
route=list(csv.DictReader((HERE/'coastal_route.csv').open()))
positions={r['key']:i for i,r in enumerate(route)}
assert len(positions)==len(route)
# More distant non-Florida landmarks need only their correct side of the state boundary.
for name in ('patrick space force base',): positions[name]=positions['patrick air force base']
for name in ('fire island inlet','port jefferson harbor','montauk point','surf city'):
    positions[name]=len(route)+1

def match(segment):
    s=norm(segment)
    found=defaultdict(set)
    reasons=[]
    if len(re.findall(r'\b(?:to|through)\b',s.split('including')[0]))>1:
        return found,'ambiguous_composite'
    for label,fips in BAYS.items():
        if re.search(r'\b'+label+r'\b',s):
            for f in fips: found[f].add('named area: '+label)
    if 'st johns river' in s:
        if 'south of the fuller warren bridge to georgetown' in s:
            river=['12031','12019','12109','12107']
        elif 'south of julington' in s:
            # Restrict a reach with open upstream extent to the first two named shore counties.
            river=['12019','12109']
        elif 'portions of' in s:
            river=[]  # An unspecified piece of the river has no separate county attribution.
        else:
            river=['12031'] # Conservative lower estuary only.
        for f in river: found[f].add('named St Johns reach')
    if s=='dry tortugas' or s=='the dry tortugas':
        return found,'remote_park_no_county_reference'
    body=s.split('including')[0].strip()
    if re.match(r'^(florida keys from )?ocean reef to (the )?dry tortugas$',body):
        found['12087'].add('named Florida Keys reach')
    elif 'st johns river' not in body:
        endpoints=re.split(r'\s+(?:to|through)\s+',body)
        if len(endpoints)==2:
            aa,bb=map(endpoint,endpoints)
            if {aa,bb}=={'ocean reef','dry tortugas'}:
                found['12087'].add('named Florida Keys reach')
            elif aa in positions and bb in positions:
                a,b=sorted([positions[aa],positions[bb]])
                for loc in route[a+1:b]:
                    if loc['county_fips']: found[loc['county_fips']].add('open coast: '+loc['key'])
                reasons.append('verified_range')
            else:
                reasons.append('unresolved_endpoint: '+', '.join(p for p in (aa,bb) if p not in positions))
    if found:
        return found,'mapped'+(' / '+', '.join(r for r in reasons if 'unresolved' in r) if any('unresolved' in r for r in reasons) else '')
    if 'verified_range' in reasons: return found,'no_florida_reference_in_range'
    if reasons:return found,' / '.join(reasons)
    if any(lbl in s for lbl in OUTSIDE_IDENTITIES):return found,'outside_florida'
    return found,'unresolved_area'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preliminary',action='store_true')
    args=ap.parse_args()
    src=ARCHIVE/('candidate_segments.csv' if args.preliminary else 'segments.csv')
    stem='preliminary_' if args.preliminary else ''
    if not args.preliminary:
        archive_receipt=json.loads((ARCHIVE/'receipt.json').read_text())
        assert archive_receipt['status']=='PASS' and archive_receipt['files']['segments.csv']==digest(src)
        audit=json.loads((HERE/'spatial_audit.json').read_text())
        assert audit['status']=='PASS' and audit['route_sha256']==digest(HERE/'coastal_route.csv')
    lines=list(csv.DictReader(src.open()))
    hits=[];allrows=[]
    for i,row in enumerate(lines):
        assert float(row['upper_ft'])>=float(row['lower_ft'])>=0 and row['advisory_id']
        fips,why=match(row['segment'])
        allrows.append(dict(row=i,advisory_id=row['advisory_id'],segment=row['segment'],status=why,county_count=len(fips)))
        for f,refs in sorted(fips.items()):
            hits.append(dict(advisory_id=row['advisory_id'],storm_id=row['storm_id'],county_fips=f,lower_ft=row['lower_ft'],upper_ft=row['upper_ft'],
                             segment=row['segment'],matched_by=' | '.join(sorted(refs))))
    def temp_csv(name,rows):
        path=HERE/(stem+name)
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return tmp,path
    a,ag=temp_csv('segment_disposition.csv',allrows)
    b,bg=temp_csv('segment_counties.csv',hits)
    receipt=dict(status='PASS',source_sha256=digest(src),route_sha256=digest(HERE/'coastal_route.csv'),
        code_sha256=digest(Path(__file__)),source_manifest_sha256=digest(HERE/'source/manifest.json'),
        source_rows=len(lines),unique_labels=len({r['segment'] for r in lines}),mapped_segments=sum(bool(x['county_count']) for x in allrows),
        county_matches=len(hits),counties=len({r['county_fips'] for r in hits}),status_counts=dict(Counter(x['status'] for x in allrows)),
        dispositions_sha256=digest(a),segment_counties_sha256=digest(b))
    a.replace(ag)
    (HERE/(stem+'receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    b.replace(bg)
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
