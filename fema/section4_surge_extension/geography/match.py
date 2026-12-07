"""Assign coastal forecast segments to counties from fixed landmarks and direct waterbody shores."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import json
import hashlib
HERE=Path(__file__).resolve().parent
PUB=HERE.parent/'weather/published'


def endpoint(value):
    value=re.sub(r',\s*(?:la|tx|ms|nc|sc|va|nj)\b','',value.lower()).strip().replace('.','').replace("'","")
    return {'surf city nc':'surf city'}.get(value,value)


def main():
    coast=list(csv.DictReader((HERE/'verified_coast.csv').open()))
    index={r['location']:(i,r['area']) for i,r in enumerate(coast) if not r['county']}
    water=defaultdict(list)
    for row in csv.DictReader((HERE/'waterbodies.csv').open()):
        water[row['key']].append((row['county_fips'],row['key']))
    waters={'neuse and bay rivers':['neuse river','bay river'], 'pamlico and pungo rivers':['pamlico river','pungo river'],
            'albemarle and pamlico sound':['albemarle sound','pamlico sound']}
    outside={'chesapeake bay south of colonial beach','delaware bay','james and york rivers','lower potomac river','rappahannock river','upper chesapeake bay','pensacola bay','mobile bay'}
    mapped=[]; disposition=[]
    for obs in csv.DictReader((PUB/'segments.csv').open()):
        text=obs['segment'].lower()
        coastpart,sep,baypart=text.partition(' including ')
        features=[]
        if ' to ' in coastpart:
            a,b=map(endpoint,coastpart.split(' to '))
            if a not in index or b not in index: raise ValueError((a,b))
            i,area=index[a];j,end_area=index[b]
            assert area==end_area
            lo,hi=sorted([i,j])
            features.extend((r['fips'],r['location']) for r in coast[lo+1:hi] if r['fips'])
        else:
            baypart=coastpart
        if baypart:
            for key in waters.get(baypart,[baypart]):
                assert key in water or key in outside,key
                features.extend(water[key])
        counties=defaultdict(list)
        for county,evidence in features:counties[county].append(evidence)
        disposition.append(dict(advisory_id=obs['advisory_id'],segment=obs['segment'],counties=len(counties),
                                 basis='shoreline landmark / named water' if counties else 'outside three landfall states'))
        for county,locations in sorted(counties.items()):
            mapped.append(dict(**obs,county_fips=county,evidence=' | '.join(sorted(set(locations)))))
    for filename,rows in [('matches.csv',mapped),('disposition.csv',disposition)]:
        with (HERE/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=dict(range_rows=len(disposition),mapped_range_rows=sum(r['counties']>0 for r in disposition),county_segment_rows=len(mapped),
        sha256={p.name:sha(p) for p in [PUB/'segments.csv',HERE/'verified_coast.csv',HERE/'waterbodies.csv',HERE/'matches.csv',Path(__file__)]})
    (HERE/'mapping_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
