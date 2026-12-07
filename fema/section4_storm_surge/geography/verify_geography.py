"""Independently verify shoreline reference point locations, catalog matches and range behavior."""
import csv
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile
from collections import defaultdict
from shapely.geometry import Point,shape
import shapefile
from map_segments import HERE,route,positions,norm,match,digest,endpoint,ALIASES

def point_check():
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(HERE/'source/counties.zip') as z:
            for name in z.namelist():
                if name.endswith(('.dbf','.shp','.shx')): z.extract(name,td)
        r=shapefile.Reader(str(next(Path(td).glob('*.shp'))),encoding='latin1')
        data={rec.GEOID:(rec.NAME,shape(r.shape(rec.oid).__geo_interface__)) for rec in r.iterRecords() if rec.STATEFP=='12'}
    results=[]
    for loc in route:
        if not loc['county_fips']:continue
        fips=loc['county_fips'];p=Point(float(loc['lon']),float(loc['lat']))
        county,geom=data[fips]
        assert geom.covers(p),(loc['key'],geom.distance(p))
        results.append(dict(reference=loc['key'],fips=fips,county=county,longitude=p.x,latitude=p.y,within_county_2015=True))
    with (HERE/'verified_references.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    return len(results)

def check_cases():
    cases={
      'AL/FL border to Okaloosa/Walton county line, FL':['12033','12113','12091'],
      'Dauphin Island, AL to AL/FL Border':[],
      'Ocean Springs, MS to Indian Pass, FL':['12033','12113','12091','12131','12005','12045'],
      'Flagler/Volusia County Line, FL to Altamaha Sound, GA':['12035','12109','12031','12089'],
      'Mouth of the St. Mary’s River to Savannah River':[],
      'Middle of Longboat Key, FL to Englewood, FL':['12115'],
      'Tampa Bay':['12103','12057','12081'],
      'Anclote River, FL to Middle of Longboat Key, FL':['12103','12081'],
      'Middle of Longboat Key to Anclote River including Tampa Bay':['12103','12081','12057'],
      'Charlotte Harbor':['12015','12071'],
      'Ocean Reef, FL to Dry Tortugas including Florida Bay':['12086','12087'],
      'Dry Tortugas':[],
      'Suwannee River to Chassahowitzka':['12017','12075'],
      'Pensacola Bay, Choctawhatchee Bay, and Saint Andrew Bay':['12033','12113','12131','12091','12005'],
      'Unverified location to Indian Pass':[],
      'St. Johns River south of the Fuller Warren Bridge to Georgetown Florida':['12031','12019','12109','12107'],
      'Dry Tortugas and Florida Keys':['12087'],
    }
    for s,expected in cases.items():
        found,why=match(s)
        assert set(found)==set(expected),(s,found,expected,why)
    return len(cases)

def catalog_check():
    rows=csv.DictReader((HERE/'source/nhc_points.csv').open())
    def ckey(n):
        n=norm(n).replace('saint ','st ').replace('mouth of the ','').replace('mouth of ','').replace('mt. ','mt ')
        n=n.replace(' /','/').replace('/ ','/').replace('st. ','st ').replace('mississppi','mississippi').replace('mouth pearl river','pearl river')
        return ALIASES.get(n,n)
    cat=defaultdict(list)
    for r in rows:cat[ckey(r['name'])].append(r)
    place_alias={'clearwater beach':'clearwater', 'middle of longboat key':'longboat key','patrick air force base':'patrick space force base'}
    evidence=[]
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(HERE/'source/places.zip') as z:
            for name in z.namelist():
                if name.endswith(('.dbf','.shp','.shx')):z.extract(name,td)
        p=shapefile.Reader(str(next(Path(td).glob('*.shp'))),encoding='latin1')
        flagler=next(rec for rec in p.iterRecords() if rec.NAME=='Flagler Beach')
        spot=shape(p.shape(flagler.oid).__geo_interface__).representative_point()
    for r in route:
        if r['county_fips']:continue
        key=r['key']
        rec=cat[ckey(key)] or cat.get(ckey(place_alias.get(key,'')),[])
        example=sorted(rec,key=lambda x:x['source'])[:1]
        evidence.append(dict(label=key,lat=example[0]['y'] if example else '',lon=example[0]['x'] if example else '',
             catalog_names=' | '.join(sorted({x['name'] for x in rec})),catalog_sources=' | '.join(sorted({x['source'] for x in rec})),
             evidence='archived NHC coastal catalog' if rec else 'published advisory endpoint; manually ordered geography'))
        if key=='flagler beach' and not rec:
            evidence[-1].update(lat=spot.y,lon=spot.x,catalog_names='Flagler Beach',catalog_sources='2015 Census Florida places',
                                evidence='Point on 2015 Census place polygon')
    with (HERE/'endpoint_evidence.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(evidence[0]));w.writeheader();w.writerows(evidence)
    return sum(x['evidence']=='archived NHC coastal catalog' for x in evidence)

def main():
    manifest=json.loads((HERE/'source/manifest.json').read_text())
    for entry in manifest['sources']:
        assert digest(HERE/'source'/entry['path'])==entry['sha256']
    sites=point_check();tests=check_cases();labels=catalog_check()
    info=dict(status='PASS',reference_count=sites,geometry='2015 US Census cartographic boundary counties at 1:500,000; exact point-in-polygon coverage for each reference',
              county_source_sha256=digest(HERE/'source/counties.zip'),manual_rule_tests=tests,catalogued_route_labels=labels,
              code_sha256=digest(Path(__file__)),route_sha256=digest(HERE/'coastal_route.csv'))
    (HERE/'spatial_audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':main()
