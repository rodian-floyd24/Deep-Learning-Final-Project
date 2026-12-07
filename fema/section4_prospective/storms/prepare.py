"""Freeze the feature roster for the untouched, later event before acquiring scores."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from section4_surge_extension.source import acquire as release

release.HERE = HERE
INVENTORY = ROOT / 'section4_surge_gate/source/post_beryl_inventory.json'
EVENT = 'AL082024'
LABEL = 'Tropical Cyclone Eight'
QUERY = release.filt('NC', 2024) + f" and floodEvent eq '{LABEL}'"


def main():
    inventory = json.loads(INVENTORY.read_text())
    assert inventory['metadata_only'] and inventory['label_by_state'] == [
        {'floodEvent': LABEL, 'state': 'NC', 'n': 625}
    ]
    signature = release.api.signature()
    assert signature == inventory['release'], 'Pinned release unavailable'
    rows, count, page = release.load_page('features', QUERY, release.COLS, 0)
    assert count == len(rows) and release.api.signature() == signature
    features = pd.DataFrame(rows)
    assert features.id.is_unique and features.yearOfLoss.eq(2024).all()
    assert features.state.eq('NC').all() and features.floodEvent.eq(LABEL).all()
    lost, opened, asof = (release.date(features[key]) for key in ('dateOfLoss', 'openDate', 'asOfDate'))
    assert lost.dt.year.eq(2024).all() and asof.eq(pd.Timestamp(release.ASOF, tz='UTC')).all()
    valid = lost.le(opened) & opened.le(asof)
    keep = valid & opened.le(asof - pd.DateOffset(years=2))
    features = features.loc[keep].copy()
    prior = [
        ROOT / 'section4_surge_extension/source/claims.parquet',
        ROOT / 'section4_surge_gate/source/claims.parquet',
        *(ROOT / f'section4_storm_surge/inputs/{split}.parquet' for split in ('development', 'test_features', 'later_features')),
    ]
    overlaps = {}
    for path in prior:
        old = pd.read_parquet(path, columns=['id','storm'])
        overlaps[str(path.relative_to(ROOT))] = int(features.id.isin(old.id).sum())
        assert EVENT not in set(old.storm)
    for split in ('train','validation'):
        path = ROOT / f'section4_rainfall/models/run_01/common_{split}_ids.npy'
        overlaps[str(path.relative_to(ROOT))] = int(features.id.isin(np.load(path,allow_pickle=False)).sum())
    assert not any(overlaps.values())
    cutoff = pd.concat([opened,lost+pd.Timedelta(days=1)],axis=1).min(axis=1).loc[keep]
    features['storm'] = EVENT
    features['storm_name'] = 'Potential Tropical Cyclone Eight'
    features['maturity_days'] = (asof-opened).loc[keep].dt.days
    features['cutoff_utc'] = cutoff.dt.strftime('%Y-%m-%dT00:00:00Z')
    fips = features.countyCode.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    features['county_fips'] = fips.where(fips.str.fullmatch(r'37\d{3}',na=False),'UNKNOWN')
    assert len(features) > 0 and features.maturity_days.ge(730).all()
    path = HERE/'claims.parquet'
    features.to_parquet(path,index=False)
    keys = features[['county_fips','cutoff_utc']].drop_duplicates().sort_values(['cutoff_utc','county_fips'])
    keys.to_csv(HERE/'keys.csv',index=False)
    out = dict(created=datetime.now(timezone.utc).isoformat(),event=EVENT,release=signature,query=QUERY,
               all_positive=count,eligible=len(features),invalid_chronology=int((~valid).sum()),
               insufficient_followup=int((valid&~keep).sum()),prior_claim_id_overlap=overlaps,
               min_maturity_days=int(features.maturity_days.min()),source_page=page,
               protocol_sha256=release.sha(HERE/'protocol.md'),claims_sha256=release.sha(path),
               keys_sha256=release.sha(HERE/'keys.csv'),payment_amounts_read=False)
    (HERE/'feature_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
    print(features.groupby('cutoff_utc').size())
if __name__ == '__main__':
    main()
