"""Bind publicly released CPI-U levels to each 2026 loss month without using a future annual index."""
import hashlib
import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
SERIES = 'CUUR0000SA0'
URL = f'https://api.bls.gov/publicAPI/v2/timeseries/data/{SERIES}'
# The official archive confirms the index printed in each initial news release.
# Nov 2025 through Oct 2026, starting with the price month used for January 2026 losses.
ARCHIVED = [
    ('2025-11','12182025',324.122), ('2025-12','01132026',324.054),
    ('2026-01','02132026',325.252), ('2026-02','03112026',326.785),
    ('2026-03','04102026',330.213), ('2026-04','05122026',333.020),
    ('2026-05','06102026',335.123), ('2026-06','07142026',333.952),
    ('2026-07','08122026',333.918), ('2026-08','09112026',334.980),
    ('2026-09','10142026',336.940), ('2026-10','11102026',337.511),
]


def run():
    cache = HERE/'source/bls_2025_2026.json'
    if not cache.exists():
        r = requests.get(URL,params={'startyear':2025,'endyear':2026,'annualaverage':'true'},timeout=30)
        r.raise_for_status()
        partial = cache.with_suffix('.partial')
        partial.write_bytes(r.content)
        partial.replace(cache)
    raw = json.loads(cache.read_bytes())
    series = raw['Results']['series']
    assert raw['status']=='REQUEST_SUCCEEDED' and len(series)==1 and series[0]['seriesID']==SERIES
    indices = {(row['year'],row['period']):row['value'] for row in series[0]['data']}
    base = float(indices['2025','M13'])
    assert base==321.943
    calendar = {}
    for month, stamp, index in ARCHIVED:
        year,mm=month.split('-')
        assert index==float(indices[year,'M'+mm])
        released = datetime.strptime(stamp,'%m%d%Y').date()
        calendar[month]={'index':index,'released':released.isoformat(),
                         'url':f'https://www.bls.gov/news.release/archives/cpi_{stamp}.htm'}
    mapping = {}
    for month in pd.period_range('2026-01','2026-11',freq='M'):
        older = calendar[str(month-2)]
        assert date.fromisoformat(older['released']) < month.start_time.date()
        current = calendar[min(str(month),'2026-10')]
        assert date.fromisoformat(current['released']) <= date(2026,11,16)
        mapping[str(month)]={'price_month':str(month-2),'release':older['released'],'index':older['index'],
                             'factor':base/older['index'],'secondary_price_month':min(str(month),'2026-10'),
                             'secondary_index':current['index'],'secondary_factor':base/current['index']}
    doc = {'series':SERIES,'base_2025_annual':base,
           'method':'2025 annual CPI-U divided by the CPI-U two calendar months before the date of loss. '
                    'This published lagged index approximates 2025 purchasing power. It is not an input to the frozen models.',
           'secondary_method':'Same-month CPI-U as known at extract; carry October forward for November only.',
           'source':URL+'?startyear=2025&endyear=2026&annualaverage=true',
           'source_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),
           'bls_release_archive':'https://www.bls.gov/bls/news-release/cpi.htm','release_calendar':calendar,'months':mapping}
    (HERE/'source/cpi.json').write_text(json.dumps(doc,indent=2)+'\n')
    return doc
