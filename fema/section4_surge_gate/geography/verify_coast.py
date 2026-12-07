"""Check county attribution of fixed coastal reference locations on 2015 Census polygons."""
from pathlib import Path
from zipfile import ZipFile
import csv
import hashlib
import json
import tempfile
import shapefile
from shapely.geometry import Point, shape

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'section4_storm_surge/geography/source'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(SRC/'counties.zip') as z:
            for n in z.namelist():
                if n.endswith(('.shp','.shx','.dbf')):z.extract(n,td)
        sh=shapefile.Reader(str(next(Path(td).glob('*.shp'))),encoding='latin1')
        geoms=[(r.GEOID,r.NAME,shape(sh.shape(r.oid).__geo_interface__)) for r in sh.iterRecords() if r.STATEFP in {'22','48','37','44'}]
    rows=list(csv.DictReader((HERE/'coast.csv').open()))
    for row in rows:
        row['fips']=''
        if not row['county']:continue
        pt=Point(float(row['lon']),float(row['lat']))
        covered=[(f,n) for f,n,g in geoms if g.covers(pt)]
        if len(covered)!=1 or covered[0][1]!=row['county']:
            candidates=sorted((round(g.distance(pt),4),f,n) for f,n,g in geoms)[:3]
            print('check:',row['location'],row['county'],covered,candidates,flush=True)
        else:row['fips']=covered[0][0]
    assert all(row['fips'] for row in rows if row['county'])
    with (HERE/'verified_coast.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/'coast_audit.json').write_text(json.dumps(dict(source_sha256=sha(SRC/'counties.zip'),route_sha256=sha(HERE/'coast.csv'),verified_sha256=sha(HERE/'verified_coast.csv'),verified_reference_points=sum(bool(x['fips']) for x in rows)),indent=2)+'\n')
if __name__=='__main__':main()
