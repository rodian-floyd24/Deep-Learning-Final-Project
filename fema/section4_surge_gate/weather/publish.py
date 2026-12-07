"""Project verified Atlantic archive to actual intake dates; no event ID or payment is used."""
from collections import defaultdict, Counter
from datetime import timedelta, datetime
from pathlib import Path
import csv
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'archive'
OUT = HERE / 'published'
KEYS = HERE.parent / 'source' / 'keys.csv'


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / (name + '.csv')).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def t(v):
    return datetime.fromisoformat(v.replace('Z','+00:00'))


def main():
    OUT.mkdir(exist_ok=True)
    dates = {r['cutoff_utc'] for r in read(KEYS)}
    assert dates and dates <= {r['cutoff_utc'] for r in read(HERE/'inputs/context_keys.csv')}
    assert all(t(x).year != 2025 for x in dates)
    audit = json.loads((ARCHIVE / 'audit.json').read_text())
    assert audit['status'] == 'PASS' and audit['receipt_sha256'] == sha(ARCHIVE/'receipt.json')
    receipt = json.loads((ARCHIVE/'receipt.json').read_text())
    for name, expected in receipt['files'].items():
        assert sha(ARCHIVE/name) == expected
    active = [r for r in read(ARCHIVE/'active_forecasts.csv') if r['cutoff_utc'] in dates]
    keys = {r['advisory_id'] for r in active}
    docs = [r for r in read(ARCHIVE/'advisories.csv') if r['advisory_id'] in keys]
    segments = [r for r in read(ARCHIVE/'segments.csv') if r['advisory_id'] in keys]
    assert keys == {r['advisory_id'] for r in docs}
    assert all(t(r['issued_utc']) > t(r['cutoff_utc']) - timedelta(days=1) and
               t(r['available_utc']) < t(r['cutoff_utc']) for r in active)
    for name, data in [('advisories', docs), ('segments', segments), ('active_forecasts', active)]:
        write(name, data)
    sr=defaultdict(list)
    for r in segments:
        sr[r['advisory_id']].append(r)
    counts=Counter(r['cutoff_utc'] for r in active)
    rows=[]
    for d in sorted(dates):
        cur=[r for r in active if r['cutoff_utc']==d]
        heights=[float(x['upper_ft']) for r in cur for x in sr[r['advisory_id']]]
        rows.append(dict(cutoff_utc=d, active_systems=counts[d], range_rows=len(heights),
                         max_published_ft=max(heights) if heights else '',
                         published_systems='|'.join(r['storm_id'] for r in cur if sr[r['advisory_id']])))
    write('calendar',rows)
    rec=dict(status='PASS', n_dates=len(dates), active_system_cutoff_pairs=len(active), verified_documents=len(docs),
             documents_with_ranges=sum(bool(sr[r['advisory_id']]) for r in docs),
             geographic_ranges=len(segments), source_clock_policy=receipt['rules'], statuses=dict(Counter(r['status'] for r in docs)),
             source_calendar_sha256=sha(KEYS), archive_implementation_sha256={n:sha(ARCHIVE/n) for n in ['acquire.py','process.py','release.py','verify.py']},
             archive_audit_sha256=sha(ARCHIVE/'audit.json'), source_release_sha256=sha(ARCHIVE/'receipt.json'),
             release_sha256={n:sha(OUT/n) for n in ['advisories.csv','segments.csv','active_forecasts.csv','calendar.csv']},
             parent_weather_raw_paths='../archive/', publication_code_sha256=sha(Path(__file__)))
    tmp=OUT/'receipt.partial'
    tmp.write_text(json.dumps(rec,indent=2)+'\n')
    os.replace(tmp,OUT/'receipt.json')
    print(json.dumps(rec,indent=2))


if __name__=='__main__':
    main()
