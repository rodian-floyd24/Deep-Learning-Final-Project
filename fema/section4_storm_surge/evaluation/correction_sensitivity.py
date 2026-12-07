"""Score the confirmed issue time of one Helene bulletin using the original frozen factor."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    fit = json.loads((ROOT / 'model/freeze.json').read_text())
    source = pd.read_csv(ROOT / 'archive/helene_correction_sensitivity.csv')
    receipt = json.loads((ROOT / 'archive/helene_correction_receipt.json').read_text())
    assert receipt['status'] == 'PASS' and source.context_id.is_unique
    assert pd.to_datetime(source.available_utc, utc=True).lt(pd.to_datetime(source.cutoff_utc, utc=True)).all()
    pairs = pd.read_parquet(HERE / 'test_pairs.parquet')
    keys = pd.read_parquet(ROOT / 'inputs/test_features.parquet', columns=['id','context_id'])
    scores = pairs.merge(keys, on='id', validate='one_to_one').merge(
        source[['context_id','upper_ft']], on='context_id', how='left', validate='many_to_one')
    affected = scores.upper_ft.notna()
    assert len(scores) == len(pairs) and affected.sum() == receipt['candidate_claims']
    assert scores.loc[affected, 'surge_ft'].isna().all()
    added = scores.upper_ft.ge(fit['threshold_ft'])
    assert added.sum() == receipt['newly_triggered_claims']
    revised = scores.full.where(~added, scores.baseline * fit['full_multiplier'])
    rows = []
    for name, forecast in [('baseline', scores.baseline), ('full', scores.full), ('corrected_full', revised)]:
        errors = (scores.observed - forecast)**2
        rows.append(dict(forecast=name, claims=len(scores), predicted=forecast.sum(),
                         gap=(scores.observed - forecast).sum(), claim_rmse=np.sqrt(errors.mean()),
                         storm_rmse=np.sqrt(errors.groupby(scores.storm).mean().mean())))
    result = pd.DataFrame(rows).set_index('forecast')
    primary = pd.read_csv(HERE / 'summary.csv').set_index(['panel','arm'])
    for key in ['baseline','full']:
        for c, old in [('gap','signed_gap'),('claim_rmse','claim_rmse'),('storm_rmse','storm_rmse')]:
            np.testing.assert_allclose(result.at[key, c], primary.loc[('test',key), old], rtol=1e-12)
    result.to_csv(HERE / 'correction_sensitivity.csv')


if __name__ == '__main__':
    main()
