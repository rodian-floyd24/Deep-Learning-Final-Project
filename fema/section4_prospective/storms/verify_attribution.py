"""Check state distribution of exact FEMA attribution without selecting payment amounts."""
from datetime import datetime, timezone
import json

import pandas as pd

from prepare import HERE, LABEL, release

QUERY = f"yearOfLoss eq 2024 and amountPaidOnBuildingClaim gt 0 and floodEvent eq '{LABEL}'"


def main():
    expected = json.loads((HERE/'feature_receipt.json').read_text())
    assert expected['release']==release.api.signature()
    rows,count,page=release.load_page('nationwide_attribution',QUERY,['id','state','yearOfLoss','floodEvent','asOfDate'],0)
    assert expected['release']==release.api.signature()
    frame=pd.DataFrame(rows)
    assert count==len(frame) and frame.id.is_unique and frame.yearOfLoss.eq(2024).all()
    assert frame.floodEvent.eq(LABEL).all() and release.date(frame.asOfDate).eq(pd.Timestamp(release.ASOF,tz='UTC')).all()
    target=pd.read_parquet(HERE/'claims.parquet',columns=['id'])
    assert target.id.isin(frame.id).all()
    receipt=dict(checked_utc=datetime.now(timezone.utc).isoformat(),release=expected['release'],query=QUERY,page=page,
                 rows=len(frame),state_counts=frame.state.value_counts(dropna=False).to_dict(),
                 complete_locally_scored_cohort_in_exact_tags=True,payment_amounts_downloaded=False,
                 scope='Exact FEMA event tag in all U.S. states, 2024 positive building payments, any opening date.')
    (HERE/'attribution_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__': main()
