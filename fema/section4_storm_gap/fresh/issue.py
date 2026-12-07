"""Commit all 2026 storm forecasts on intake-only inputs before analytical access to payments."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import HERE, PROJECT, put, read, sha
sys.path.insert(0,str(PROJECT))
from section4_storm_gap.model.adjust import apply, verify_freeze


def main():
    proof=HERE/'feature_receipt.json'
    features=HERE/'features_2026.parquet'
    roster=HERE/'cohort_2026.parquet'
    old=PROJECT/'section4_storm_modalities/models/run_01/model_freeze.json'
    freeze=HERE.parent/'model/freeze.json'
    model=verify_freeze()
    check=read(proof)
    assert check['features_sha256']==sha(features) and check['cohort_2026_sha256']==sha(roster)
    assert check['feature_only'] and model['test_outcomes_accessed'] is False
    frame=pd.read_parquet(features)
    table=apply(frame,model)
    scalar=read(old)['scalar']
    table['scalar']=table.baseline*scalar
    table['storm']=check['storm']
    assert table.storm.iloc[0] not in model['fit_storms']+model['validation_storms']
    assert np.isfinite(table[['baseline','selected','full','scalar']]).all().all()
    assert (table[['baseline','selected','full','scalar']]>0).all().all()
    assert table.id.is_unique and list(table.id)==list(pd.read_parquet(roster,columns=['id']).id)
    out=HERE/'issued_2026.parquet'
    receipt=HERE/'issue_receipt.json'
    if receipt.exists():
        original=read(receipt)
        assert original['forecasts_sha256']==sha(out) and pd.read_parquet(out).equals(table)
        assert original['feature_receipt_sha256']==sha(proof) and original['freeze_sha256']==sha(freeze)
        return
    table.to_parquet(out,index=False)
    assert pd.read_parquet(out).equals(table)
    put(receipt,dict(committed_utc=datetime.now(timezone.utc).isoformat(), feature_only=True, storms=[check['storm']],
                     n=len(table), models=['baseline','selected','full','scalar'], scalar=scalar, forecasts_sha256=sha(out),
                     freeze_sha256=sha(freeze), prior_scalar_freeze_sha256=sha(old), feature_receipt_sha256=sha(proof),
                     target_expected_sha256=check['raw_target_prior_sha256'],ids_expected_sha256=check['original_id_sha256'],
                     features_sha256=sha(features),scoring_code_sha256=sha(HERE/'score.py'),forecast_code_sha256=sha(Path(__file__))))
    print('Four forecasts committed',len(table))


if __name__=='__main__':
    main()
