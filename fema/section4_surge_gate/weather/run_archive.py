"""Reuse the frozen surge release and verifier on additional intake dates, without opening outcomes."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[1] / 'section4_storm_surge' / 'archive'
ARCHIVE = HERE / 'archive'
ARCHIVE.mkdir(exist_ok=True)
(HERE / 'inputs').mkdir(exist_ok=True)
for module in ('acquire.py', 'process.py', 'release.py', 'verify.py'):
    shutil.copyfile(ORIGINAL / module, ARCHIVE / module)
# Two historical WMO typographical errors: decode clocks and advisory identity without
# altering the archived bytes, supersession policy, or any numerical forecast extraction.
parser_path=ARCHIVE/'process.py'
parser_source=parser_path.read_text().replace('m=DATE.search(s[:1100])',
    "m=DATE.search(s[:1100].replace('Sep 022019','Sep 02 2019').replace('SEP 022019','SEP 02 2019'))")
line="            if not (w and body and sid and adv):"
repair="""            if adv is None and 'WTNT34 KWNH 020545' in s[:120] and 'POST-TROPICAL CYCLONE HARVEY ADVISORY NUMBER ...CORRECTED' in s[:350]:
                # Immediately preceding and succeeding wire transmissions for this printed issue
                # are both numbered 51. All three versions are retained with their actual clocks.
                adv=ADNO.search('Advisory Number 51')
"""
assert line in parser_source
parser_path.write_text(parser_source.replace(line,repair+line))
sys.path.insert(0, str(ARCHIVE))
import acquire
original_get = acquire.get


def get(url, path, params=None):
    new = ARCHIVE / path
    old = ORIGINAL / path
    if old.exists() and old.with_suffix('.json').exists() and not new.exists():
        new.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(old, new)
        shutil.copyfile(old.with_suffix('.json'), new.with_suffix('.json'))
    return original_get(url, path, params)


acquire.get = get
if __name__ == '__main__':
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from datetime import datetime, timezone, timedelta
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument('--calendar', type=Path)
    parser.add_argument('--prefetch', action='store_true')
    args = parser.parse_args()
    if args.calendar:
        paths = pd.read_csv(args.calendar, usecols=['cutoff_utc'])
        cuts = pd.to_datetime(paths.cutoff_utc, utc=True)
    elif args.prefetch:
        ranges = [('2020-08-24','2020-09-04'), ('2020-10-07','2020-10-18'), ('2020-10-26','2020-11-05'),
                  ('2019-07-10','2019-07-21'), ('2019-09-03','2019-09-12'), ('2018-09-10','2018-09-25'),
                  ('2017-08-22','2017-09-13'), ('2021-08-18','2021-08-29'), ('2024-06-15','2024-06-25')]
        cuts = pd.DatetimeIndex(t for lo, hi in ranges for t in pd.date_range(lo, hi, tz='UTC'))
    else:
        parser.error('Specify --calendar or --prefetch')
    assert not any(t.year == 2025 for t in cuts)
    unique = pd.DatetimeIndex(sorted(set(cuts))).strftime('%Y-%m-%dT%H:%M:%SZ')
    pd.DataFrame({'cutoff_utc': unique}).to_csv(HERE / 'inputs/context_keys.csv', index=False)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(acquire.acquire_indices), pool.submit(acquire.acquire_afos)]
        for f in futures:
            f.result()
    subprocess.run([sys.executable, str(ARCHIVE / 'release.py')], check=True)
    subprocess.run([sys.executable, str(ARCHIVE / 'verify.py')], check=True)
