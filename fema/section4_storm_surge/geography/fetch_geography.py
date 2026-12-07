"""Cache and fingerprint NHC coastal communication points and 2015 Census geographies."""
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import requests
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE/'source'

def main():
    src={}
    nhc='https://www.nhc.noaa.gov/gis/breakpoints/'
    for year in [2015,2016,2017,2018,2020,2021,2022,2023,2024,2026]:
        for kind in ['Breakpoints','SS_Communication_Pts']:
            if kind.startswith('SS') and year in [2016,2018]: continue
            name=f'{kind}_{year}.kmz'
            src[name]=nhc+('current/' if year==2026 else 'archive/')+name
    src['counties.zip']='https://www2.census.gov/geo/tiger/GENZ2015/shp/cb_2015_us_county_500k.zip'
    src['places.zip']='https://www2.census.gov/geo/tiger/GENZ2015/shp/cb_2015_12_place_500k.zip'
    def load(item):
        name,url=item
        path=ROOT/name
        if not path.exists():
            r=requests.get(url,timeout=50);r.raise_for_status()
            path.write_bytes(r.content)
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        return {'path':name,'url':url,'sha256':h}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool: manifest=list(pool.map(load,src.items()))
    (ROOT/'manifest.json').write_text(json.dumps(dict(retrieved_utc=datetime.now(timezone.utc).isoformat(),sources=manifest),indent=2))
    pts=[]
    for x in manifest:
        if not x['path'].endswith('.kmz'):continue
        with ZipFile(ROOT/x['path']) as z:
            doc=ET.fromstring(z.read('doc.kml'))
        for entry in doc.findall('.//{*}Placemark'):
            xy=entry.find('.//{*}Point/{*}coordinates')
            if xy is None: continue
            try:
                lon,lat=map(float,xy.text.strip().split(',')[:2])
            except (ValueError, AttributeError):
                continue
            if -101<lon<-65 and 20<lat<50:
                pts.append(dict(name=entry.find('{*}name').text,x=lon,y=lat,source=x['path']))
    pd.DataFrame(pts).to_csv(ROOT/'nhc_points.csv',index=False)
    print(len(pts),'source points')
if __name__=='__main__':main()
