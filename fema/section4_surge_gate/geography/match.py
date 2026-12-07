"""Map the original bulletin bounds to verified coastal reference points and tidal waters."""
from collections import defaultdict
from pathlib import Path
import csv
import re
import json
import hashlib

HERE=Path(__file__).resolve().parent
PUB=HERE.parent/'weather/published'

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def output(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def norm(label):
    text=label.lower().strip(' ,').replace('.','').replace("'","")
    text=re.sub(r'[, ]+(?:la|tx|ms|nc|sc|va|nj|al|fl|ri|ma|ny)$','',text).strip(' ,')
    text=re.sub(r'^the ','',text)
    return {'surf city nc':'surf city','mississippi/alabama border':'ms/al border',
        'north carolina/virginia border':'nc/va border','west of holly beach':'holly beach',
        'n entrance padre island natl seashore':'n entrance padre island ns',
        'national seashore of padre island':'n entrance padre island ns'}.get(text,text)

# Locations wholly outside the studied TX, LA, NC, RI shoreline. Known Florida-only segments
# can be active at a Texas cutoff. Geographic names here do not use the claim's cyclone ID.
outside_shore={norm(x) for x in ['ana maria island','anclote river','anna maria island','boca raton',
     'flagler/volusia county line','cape sable','captiva','clearwater beach','north of clearwater beach',
     'bonita beach','ochlockonee river','jupiter inlet','north miami beach','card sound bridge',
     'aucilla river','north of north miami beach','venice','west of aucilla river','SW Florida from Captiva',
     'sarasota','fernandina beach',
     'lantana','volusia/brevard county line','flagler/volusia county line','north of deerfield beach']}
outside_water=['mobile bay','pensacola bay','choctawhatchee bay','saint andrew bay','florida keys','florida key',
     'tampa bay','biscayne bay','british and us virgin islands except st croix','northern coast of puerto rico',
     'southern coast of puerto rico and st croix','card sound bridge through cape sable',
     'buzzards bay','vineyard sound','nantucket sound','delaware bay','cape cod bay',
     'long island sound','north shore of long island']
outside_whole={'card sound bridge through cape sable, including the florida keys',
               'british and u.s. virgin islands except st. croix','northern coast of puerto rico',
               'southern coast of puerto rico and st. croix','sw florida from captiva to cape sable'}
def main():
    coast=read(HERE/'verified_coast.csv')
    index={r['location']:(i,r['area']) for i,r in enumerate(coast) if not r['county']}
    water=defaultdict(list)
    for r in read(HERE/'waterbodies.csv'):water[r['key']].append((r['county_fips'],r['key']))
    mapped=[];status=[]
    for obs in read(PUB/'segments.csv'):
        raw=obs['segment'].lower().strip()
        line=raw.replace(', including ',' including ')
        shore,_,bays=line.partition(' including ')
        locs=[]; combo=False
        if ' to ' in shore and raw not in outside_whole:
            a,b=map(norm,shore.split(' to '))
            if a in index and b in index:
                lo,ar=index[a];hi,br=index[b];assert ar==br,(a,b,ar,br)
                lo,hi=sorted([lo,hi])
                locs.extend((r['fips'],r['location']) for r in coast[lo+1:hi] if r['fips'])
            elif not ({a,b}<=outside_shore):raise ValueError(('unmapped coastline',a,b,raw))
        elif raw not in outside_whole:
            bays=shore
        if bays and raw not in outside_whole:
            terms=bays.lower().strip().removeprefix('the ')
            # NHC sometimes uses a single final plural for a list of named tidal rivers.
            if terms.endswith(' rivers'):
                terms=terms.removesuffix(' rivers')
                rivers=[s.strip()+' river' for s in re.split(r',\s*(?:and )?| and ',terms) if s.strip()]
            else:
                rivers=[s.strip() for s in re.split(r',\s*(?:and )?| and ',terms) if s.strip()]
            for s in rivers:
                if s in water:locs.extend(water[s])
                else:assert s in outside_water,(raw,s)
        counties=defaultdict(set)
        for code,loc in locs:counties[code].add(loc)
        for code,proof in sorted(counties.items()):
            mapped.append(dict(**obs,county_fips=code,evidence=' | '.join(sorted(proof))))
        status.append(dict(advisory_id=obs['advisory_id'],segment=obs['segment'],county_matches=len(counties),
                           basis='verified county point or named tidal shore' if counties else 'wholly outside studied shoreline'))
    output('matches.csv',mapped);output('disposition.csv',status)
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    files=[PUB/'segments.csv',HERE/'verified_coast.csv',HERE/'coast_audit.json',HERE/'waterbodies.csv',HERE/'water_receipt.json',HERE/'matches.csv',Path(__file__)]
    note=dict(segment_rows=len(status),mapped_ranges=sum(r['county_matches']>0 for r in status),county_segment_rows=len(mapped),sha256={p.name:sha(p) for p in files})
    (HERE/'mapping_receipt.json').write_text(json.dumps(note,indent=2)+'\n')
if __name__=='__main__':main()
