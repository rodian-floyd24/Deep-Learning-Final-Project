"""Use only pre-storm census hydrography to assign direct-shore counties to named surge areas."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import requests
import shapefile
from shapely.geometry import shape, box

ROOT=Path(__file__).resolve().parent
COUNTIES=ROOT.parents[1]/'section4_storm_surge/geography/source/counties.zip'
CACHE=ROOT/'water_sources'
BASE='https://www2.census.gov/geo/tiger/TIGER2016/AREAWATER/'
# Generous search domains for exactly named coastal bays/lakes/sounds. River boxes retain
# lower estuarine reaches only; their western caps are near New Bern, Bayboro, Washington,
# and Belhaven. A matching name upstream of the cap cannot add a county.
DOMAINS={
    'narragansett bay':('44',(-71.48,41.36,-71.17,41.83)),
    'sabine lake':('48|22',(-93.99,29.65,-93.72,30.02)),
    'calcasieu lake':('22',(-93.47,29.78,-93.21,30.06)),
    'galveston bay':('48',(-95.12,29.07,-94.33,29.84)),
    'matagorda bay':('48',(-96.92,28.25,-95.73,28.87)),
    'corpus christi bay':('48',(-97.44,27.52,-96.99,28.02)),
    'lake maurepas':('22',(-90.75,30.15,-90.4,30.37)),
    'lake pontchartrain':('22',(-90.56,29.94,-89.64,30.42)),
    'lake borgne':('22',(-89.93,29.78,-89.29,30.26)),
    'vermilion bay':('22',(-92.22,29.43,-91.65,29.90)),
    'pamlico sound':('37',(-76.64,34.74,-75.41,35.97)),
    'albemarle sound':('37',(-76.84,35.82,-75.57,36.22)),
    'neuse river':('37',(-77.04,34.86,-76.43,35.16)),
    'bay river':('37',(-76.78,35.10,-76.43,35.23)),
    'pamlico river':('37',(-77.06,35.27,-76.43,35.58)),
    'pungo river':('37',(-76.72,35.30,-76.43,35.55)),
}

def sha(content):
    return hashlib.sha256(content).hexdigest()

def reader(z):
    args={kind:BytesIO(z.read(next(s for s in z.namelist() if s.endswith('.'+kind))))
          for kind in ('shp','dbf','shx')}
    return shapefile.Reader(**args, encoding='latin1')

def get_water(county):
    key, name, use=county
    url=BASE+f'tl_2016_{key}_areawater.zip'
    dest=CACHE/url.rsplit('/',1)[-1]
    if not dest.exists():
        for n in range(3):
            try:
                response=requests.get(url,timeout=(15,90));response.raise_for_status()
                content=response.content
                with ZipFile(BytesIO(content)) as z: assert z.testzip() is None
                tmp=dest.with_suffix('.part');tmp.write_bytes(content);tmp.replace(dest)
                break
            except requests.RequestException:
                if n==2: raise
                time.sleep(2**n)
    result=[];content=dest.read_bytes()
    with ZipFile(BytesIO(content)) as archive:
        with reader(archive) as shp:
            for r in shp.iterRecords():
                wname=(r.FULLNAME or '').strip().lower()
                wname=' '.join({'lk':'lake','riv':'river'}.get(word,word) for word in wname.split())
                if wname not in use:continue
                geom=shape(shp.shape(r.oid).__geo_interface__)
                clip=geom.intersection(box(*DOMAINS[wname][1]))
                if clip.is_empty or clip.area<=1e-9:continue
                result.append(dict(key=wname,county_fips=key,county_name=name,hydroid=r.HYDROID,
                                   census_name=r.FULLNAME,aland=r.ALAND,awater=r.AWATER,
                                   clipped_polygon_sq_degrees=round(float(clip.area),10),
                                   source=url))
    return result,{'county_fips':key,'name':name,'checked_names':sorted(use),'sha256':sha(content),'url':url}


def dump_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    CACHE.mkdir(exist_ok=True)
    subsets=[]
    with ZipFile(COUNTIES) as z:
        with reader(z) as rp:
            for r in rp.iterRecords():
                uses={k for k,v in DOMAINS.items() if r.STATEFP in v[0].split('|')}
                if not uses:continue
                geom=shape(rp.shape(r.oid).__geo_interface__)
                use={k for k in uses if geom.intersects(box(*DOMAINS[k][1]))}
                if use:subsets.append((r.GEOID,r.NAME,use))
    print('Checking',len(subsets),'county water archives',flush=True)
    allrows=[];manifest=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for rows,item in pool.map(get_water,sorted(subsets)):
            allrows.extend(rows);manifest.append(item)
    dump_csv(ROOT/'water_features.csv',allrows)
    found={}
    for r in allrows:
        found.setdefault((r['key'],r['county_fips']),[]).append(r)
    cross=[{'key':k,'county_fips':c,'evidence':'2016 Census AREAWATER, '+rr[0]['county_name']+
            ', HYDROID '+', '.join(str(r['hydroid']) for r in rr)} for (k,c),rr in sorted(found.items())]
    # The county line follows the north shore of Corpus Christi Bay. Its named water
    # polygon falls in Nueces, while historic FEMA mapping establishes a San Patricio shore.
    shore_url='https://www.govinfo.gov/content/pkg/FR-1985-02-21/pdf/FR-1985-02-21.pdf'
    cross.append({'key':'corpus christi bay','county_fips':'48409',
                  'evidence':'FEMA, 50 FR 7177 (1985), Portland shoreline at Markham Place and Shore Drive: '+shore_url})
    cross.sort(key=lambda row:(row['key'],row['county_fips']))
    assert len({(r['key'],r['county_fips']) for r in cross})==len(cross)
    assert {x['key'] for x in cross}==set(DOMAINS),set(DOMAINS)-{x['key'] for x in cross}
    dump_csv(ROOT/'waterbodies.csv',cross)
    (ROOT/'water_receipt.json').write_text(json.dumps({'method':'County-coded named water polygons intersecting the explicit geographic windows',
        'year':2016,'shore_supplement':shore_url,'geographic_windows':DOMAINS,'county_boundary_hash':sha(COUNTIES.read_bytes()),
        'downloads':manifest,'mapped_rows':len(cross),'raw_feature_count':len(allrows),
        'output_sha256':sha((ROOT/'waterbodies.csv').read_bytes())},indent=2)+'\n')
    print({k:[r['county_fips'] for r in cross if r['key']==k] for k in sorted(DOMAINS)})

if __name__=='__main__':main()
