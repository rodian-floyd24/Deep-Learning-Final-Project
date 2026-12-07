"""Reconstruct the intake-only correction and the 2026 score directly from sources."""
from datetime import datetime, timezone
from math import fsum, isfinite, sqrt
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]


def load(path):
    return json.loads(path.read_text())


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    score=load(HERE/'score_receipt.json')
    freeze=load(HERE.parent/'model/freeze.json')
    issue=load(HERE/'issue_receipt.json')
    feature=load(HERE/'feature_receipt.json')
    src=PROJECT/'section4_targeting'
    assert score['status']=='PASS' and issue['feature_only']
    assert freeze['frozen_utc'] <= issue['committed_utc'] <= score['scored_utc']
    assert hash_file(HERE/'issue_receipt.json')==score['issue_sha256']
    assert hash_file(HERE/'issued_2026.parquet')==issue['forecasts_sha256']
    assert hash_file(HERE/'paired_2026.parquet')==score['paired_sha256']
    assert hash_file(HERE/'summary_2026.csv')==score['scores_sha256']
    assert hash_file(HERE/'feature_receipt.json')==issue['feature_receipt_sha256']
    frame=pd.read_parquet(HERE/'paired_2026.parquet').set_index('id',verify_integrity=True)
    forecast=pd.read_parquet(HERE/'issued_2026.parquet').set_index('id',verify_integrity=True)
    for key in forecast:
        assert forecast[key].equals(frame[key])
    registry=pd.DataFrame(json.loads(gzip.decompress((HERE/'events_2026.json.gz').read_bytes()))['NfipClaims'])
    membership=set(registry.loc[registry.floodEvent.eq('2026-10-Isaias-HU'),'id'])
    prepared=src/'claims/prepared'
    meta=pd.read_parquet(prepared/'metadata_fresh.parquet',columns=['id','intake_valid','coverage_nominal','policyCount','countyCode','openDate','dateOfLoss','asOfDate']).set_index('id',verify_integrity=True)
    original=pd.read_parquet(src/'models/run_01/fresh_predictions.parquet',columns=['id','baseline']).set_index('id',verify_integrity=True)
    assert hash_file(src/'models/run_01/fresh_predictions.parquet')==load(src/'models/run_01/fresh_receipt.json')['predictions_sha256']
    assert set(frame.index)==set(meta.loc[meta.intake_valid].index)&membership
    np.testing.assert_array_equal(frame.baseline,original.loc[frame.index,'baseline'])
    allids=np.load(PROJECT/feature['original_id_ref'],allow_pickle=False)
    y=np.load(PROJECT/feature['raw_target_ref'],allow_pickle=False)
    assert hash_file(PROJECT/feature['raw_target_ref'])==score['source_target_sha256']
    ix=pd.Index(allids).get_indexer(frame.index)
    assert min(ix)>=0
    np.testing.assert_array_equal(frame.observed,y[ix])
    scalar=load(PROJECT/'section4_storm_modalities/models/run_01/model_freeze.json')['scalar']
    verified=[]
    for row in frame.itertuples():
        source=meta.loc[row.Index]
        b=row.baseline
        exposure=source.coverage_nominal
        count=source.policyCount
        group=('multipolicy' if pd.notna(count) and isfinite(count) and count>1 else
               'coverage_missing' if pd.isna(exposure) or not isfinite(exposure) or exposure<0 else
               'coverage_through_250k' if exposure<=250000 else 'coverage_over_250k')
        band=1+sum(b>q for q in freeze['baseline_tertiles'])
        cell=f'{group}/{band}'
        assert row.cell==cell
        expected=freeze['cell_multiplier'][cell]
        assert row.full==b*expected and row.selected==b*(1+freeze['selected_weight']*(expected-1))
        assert row.scalar==b*scalar
    summary=pd.read_csv(HERE/'summary_2026.csv',float_precision='round_trip').set_index('model',verify_integrity=True)
    for model in ('baseline','selected','full','scalar'):
        e=frame[model]-frame.observed
        metrics=[fsum(frame.observed),fsum(frame[model]),fsum(frame.observed)-fsum(frame[model]),sqrt(fsum(e*e)/len(frame))]
        row=summary.loc[model]
        np.testing.assert_allclose(metrics,[row.observed,row.predicted,row.obs_minus_pred,row.claim_rmse],rtol=1e-13)
        assert row.claim_rmse==row.storm_rmse and abs(row.obs_minus_pred)==row.absolute_gap
        verdict=bool(abs(row.obs_minus_pred)<summary.loc['baseline','absolute_gap'] and row.claim_rmse<=summary.loc['baseline','claim_rmse'] and row.storm_rmse<=summary.loc['baseline','storm_rmse'])
        assert verdict == row.pass_all
        verified.append(model)
    result=dict(status='PASS',verified_utc=datetime.now(timezone.utc).isoformat(),source_membership_rederived=True,
                prior_hybrid_intake_predictions_replayed=True,original_2026_label_vector_aligned=True,
                correction_cells_and_forecasts_recalculated_claim_by_claim=True,source_outcomes_scored_only_after_commitment=True,
                n_claims=len(frame),n_storms=frame.storm.nunique(),models=verified,score_receipt_sha256=hash_file(HERE/'score_receipt.json'))
    (HERE/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Verified',len(frame),'2026 claim forecasts for every arm.')


if __name__=='__main__':
    main()
