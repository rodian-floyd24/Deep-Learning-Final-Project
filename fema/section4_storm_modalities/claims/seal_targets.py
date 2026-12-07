"""Re-key existing sealed binary labels into a scoring-only file. Never compute a test statistic."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from roster import HERE, PREPARED, PROJECT, RELEASE, digest, write_json


def main():
    out = HERE / 'withheld'
    out.mkdir(exist_ok=True)
    roster = pd.read_parquet(HERE / 'roster.parquet',columns=['id','split','loss_date'])
    held = roster[roster.split.eq('test')]
    checks = {Path(p).name:h for h,p in (row.split(maxsplit=1) for row in
              (RELEASE.parents[1] / 'SHA256SUMS').read_text().splitlines())}
    fresh = json.loads((PREPARED / 'fresh_manifest.json').read_text())
    sources = [(RELEASE / 'id_test.npy', RELEASE / 'y_test.npy', checks['id_test.npy'], checks['y_test.npy'],
                held.loss_date.dt.year.lt(2024)),
               (PREPARED / 'id_fresh.npy', PROJECT / 'section4_rainfall/claims/withheld/y_fresh.npy',
                fresh['input_sha256']['id_fresh.npy'], fresh['target']['sha256'], held.loss_date.dt.year.eq(2024))]
    parts = []
    receipt = []
    for ip, yp, ih, yh, mask in sources:
        assert digest(ip) == ih and digest(yp) == yh
        ids = np.load(ip,mmap_mode='r',allow_pickle=False)
        y = np.load(yp,mmap_mode='r',allow_pickle=False)
        assert ids.shape == y.shape and pd.Index(ids).is_unique
        keys = held.loc[mask,'id']
        index = pd.Index(ids).get_indexer(keys)
        assert (index >= 0).all() and pd.Index(index).is_unique
        parts.append(pd.DataFrame({'id':keys.to_numpy(),'y':y[index]}))
        receipt.append(dict(id_source=str(ip.relative_to(PROJECT)),target_source=str(yp.relative_to(PROJECT)),
                            id_sha256=ih,target_sha256=yh,rows_copied=len(index)))
    data = pd.concat(parts,ignore_index=True)
    assert data.id.equals(held.id.reset_index(drop=True))
    path = out / 'test_labels.parquet'
    temp = path.with_suffix('.partial')
    data.to_parquet(temp,index=False)
    temp.replace(path)
    write_json(out / 'receipt.json',{'test_labels_sha256':digest(path),'roster_sha256':digest(HERE / 'roster.parquet'),
               'rows':len(data),'sources':receipt,'unit':'2025 USD; source observed positive building payment',
               'access':'Mechanical binary subsetting only; no held-out outcome statistics generated.'})
    print(len(data),'keyed labels in scoring-only directory')


if __name__ == '__main__':
    main()
