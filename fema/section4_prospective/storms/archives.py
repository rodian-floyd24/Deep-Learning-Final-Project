"""Run the unchanged basin-wide issue-clock verification on three new cutoff dates."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'section4_storm_surge/archive'
PREVIOUS = ROOT/'section4_surge_gate/weather/archive'
ARCHIVE = HERE/'archive'


def main():
    ARCHIVE.mkdir(exist_ok=True)
    (HERE/'inputs').mkdir(exist_ok=True)
    for name in ('acquire.py','process.py','release.py','verify.py'):
        shutil.copyfile(OLD/name, ARCHIVE/name)
    grid=pd.read_csv(HERE/'keys.csv')
    grid[['cutoff_utc']].drop_duplicates().to_csv(HERE/'inputs/context_keys.csv',index=False)
    sys.path.insert(0,str(ARCHIVE))
    import acquire
    fetch = acquire.get

    def cached_fetch(url,path,params=None):
        if not (ARCHIVE/path).exists():
            for reference in (OLD,PREVIOUS):
                if (reference/path).is_file() and (reference/path).with_suffix('.json').is_file():
                    (ARCHIVE/path).parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(reference/path,ARCHIVE/path)
                    shutil.copyfile((reference/path).with_suffix('.json'),(ARCHIVE/path).with_suffix('.json'))
                    break
        return fetch(url,path,params)

    acquire.get = cached_fetch
    with ThreadPoolExecutor(2) as pool:
        futures = (pool.submit(acquire.acquire_indices),pool.submit(acquire.acquire_afos))
        for future in futures:
            future.result()
    subprocess.run([sys.executable,str(ARCHIVE/'release.py')],check=True)
    subprocess.run([sys.executable,str(ARCHIVE/'verify.py')],check=True)
    release=json.loads((ARCHIVE/'receipt.json').read_text())
    assert release['status']=='PASS' and release['cutoffs']==grid.cutoff_utc.nunique()
    segments=pd.read_csv(ARCHIVE/'segments.csv')
    actual=float(segments.upper_ft.max())
    print(f'Maximum numerically verified forecast over all Atlantic public advisory segments: {actual:g} feet.')
    assert actual < 6, 'A potentially triggered context requires the original geographic match'


if __name__=='__main__':
    main()
