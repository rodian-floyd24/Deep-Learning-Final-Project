"""Check whether any recent Florida claims can form an explicitly named cyclone cohort.

The request covers every payment status and uses only event metadata. The year never
enters adjustment fitting, threshold setting, or calibration.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4_rainfall.claims import acquire

FIELDS = ('id', 'asOfDate', 'floodEvent', 'eventDesignationNumber', 'ficoNumber')
NAMED = re.compile(r'^(?:Hurricane|Tropical Storm)\s+([A-Za-z -]+)$')
COMPACT = re.compile(r'^(?P<year>[0-9]{4})-[0-9]{2}-(?P<name>[A-Za-z -]+)-(?P<kind>HU|TS)$')
SOURCE_VINTAGE = PROJECT / 'section4_rainfall/claims/source/manifest.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def year_events(year, asof):
    query = f"state eq 'FL' and yearOfLoss eq {year}"
    path = HERE / f'events_{year}.json.gz'
    if not path.is_file():
        params = {'$filter': query, '$select': ','.join(FIELDS), '$orderby': 'id asc',
                  '$inlinecount': 'allpages', '$top': 5000}
        response = acquire.fetch(acquire.BASE, params)
        tmp = path.with_suffix('.partial')
        tmp.write_bytes(gzip.compress(response.content, mtime=0))
        tmp.replace(path)
    source = path.read_bytes()
    page = json.loads(gzip.decompress(source))
    rows = page['NfipClaims']
    meta = page['metadata']
    assert 0 < len(rows) == int(meta['count']) < 5000 and meta['filter'] == query
    assert [r['id'] for r in rows] == sorted({r['id'] for r in rows})
    assert all(set(r)==set(FIELDS) and r['asOfDate']==asof for r in rows)
    def trim(value):
        return str(value).strip() if value is not None else ''
    def counts(field):
        return dict(Counter(trim(r[field]) or '(missing)' for r in rows))
    names = Counter()
    for r in rows:
        match = NAMED.fullmatch(trim(r['floodEvent']))
        compact = COMPACT.fullmatch(trim(r['floodEvent']))
        if match:
            names[match.group(1).strip()] += 1
        elif compact:
            assert int(compact['year']) == year
            names[compact['name'].strip()] += 1
    return dict(year=year, rows_all_payment_statuses=len(rows), source_query=meta['url'],
                query_utc=meta['rundate'], selected_fields=FIELDS, source_sha256=digest(source),
                flood_event_labels=counts('floodEvent'), edn=counts('eventDesignationNumber'),
                fico=counts('ficoNumber'), explicit_named_cyclones=dict(names),
                named_rows_total=sum(names.values()),
                no_event_name_with_any_event_code=sum(not trim(r['floodEvent']) and bool(trim(r['eventDesignationNumber']) or trim(r['ficoNumber'])) for r in rows))


def main():
    expected=acquire.read_json(SOURCE_VINTAGE)
    assert acquire.signature()==expected['signature']
    with ThreadPoolExecutor(max_workers=2) as workers:
        results=list(workers.map(lambda y:year_events(y,expected['as_of']), (2025,2026)))
    assert acquire.signature()==expected['signature']
    receipt={'as_of':expected['as_of'],'release':expected['signature'], 'checked_utc':acquire.now(),
             'payment_fields_requested':False,'payment_filters_applied':False,
             'years':results}
    path=HERE/'event_inventory.json'
    if path.exists():
        prior=acquire.read_json(path)
        assert {k:v for k,v in prior.items() if k!='checked_utc'}==json.loads(json.dumps(
            {k:v for k,v in receipt.items() if k!='checked_utc'})), 'Event inventory drift'
    else:
        acquire.write_json(path,receipt)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
