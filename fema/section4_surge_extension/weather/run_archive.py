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
        ranges = [('2024-06-24','2024-07-17'), ('2023-09-16','2023-09-30'), ('2021-08-23','2021-09-09')]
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
