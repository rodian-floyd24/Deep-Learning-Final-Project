"""Rebuild the Isaias cohort membership, forecast arithmetic and totals independently."""
from pathlib import Path
import hashlib
import json
import gzip
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'fresh'
PROJECT=HERE.parents[1]
def data(p): return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def run():
    receipt=data(SRC/'score_receipt.json'); issue=data(SRC/'issue_receipt.json')
    info=data(SRC/'feature_receipt.json')
    model=data(HERE.parent/'model/freeze.json')
    assert model['frozen_utc']<issue['committed_utc']<receipt['scored_utc']
    assert receipt['issue_sha256']==digest(SRC/'issue_receipt.json')
    assert receipt['scores_sha256']==digest(SRC/'summary_2026.csv')
    assert receipt['paired_sha256']==digest(SRC/'paired_2026.parquet')
    feat=pd.read_parquet(SRC/'features_2026.parquet').set_index('id',verify_integrity=True)
    frame=pd.read_parquet(SRC/'paired_2026.parquet').set_index('id',verify_integrity=True)
    assert frame.index.equals(feat.index)
    metadata=pd.read_parquet(PROJECT/'section4_targeting/claims/prepared/metadata_fresh.parquet')
    with gzip.open(SRC/'events_2026.json.gz','rt') as stream:
        events=pd.DataFrame(json.load(stream)['NfipClaims']).set_index('id',verify_integrity=True)
    valid=metadata.intake_valid & metadata.countyCode.astype(str).str.fullmatch(r'12\d{3}') & metadata.id.map(events.floodEvent).eq(info['fema_label'])
    assert set(metadata.loc[valid,'id'])==set(frame.index)
    ysrc=PROJECT/info['raw_target_ref']; ids=PROJECT/info['original_id_ref']
    assert digest(ysrc)==issue['target_expected_sha256'] and digest(ids)==issue['ids_expected_sha256']
    expected=pd.Series(np.load(ysrc,allow_pickle=False),index=np.load(ids,allow_pickle=False)).loc[frame.index]
    np.testing.assert_array_equal(expected,frame.observed)
    frozen=data(PROJECT/'section4_storm_modalities/models/run_01/model_freeze.json')
    np.testing.assert_array_equal(frame.scalar,feat.baseline*frozen['scalar'])
    b1,b2=model['baseline_tertiles']
    ratios=[]
    for r in feat.itertuples():
        band=1 if r.baseline<=b1 else (2 if r.baseline<=b2 else 3)
        if pd.notna(r.policyCount) and np.isfinite(r.policyCount) and r.policyCount>1: g='multipolicy'
        elif pd.isna(r.coverage_nominal) or not np.isfinite(r.coverage_nominal) or r.coverage_nominal<0: g='coverage_missing'
        elif r.coverage_nominal<=250000: g='coverage_through_250k'
        else: g='coverage_over_250k'
        ratios.append(model['cell_multiplier'][f'{g}/{band}'])
    factors=np.array(ratios)
    np.testing.assert_array_equal(frame.full,feat.baseline*factors)
    np.testing.assert_array_equal(frame.selected,feat.baseline*(1+model['selected_weight']*(factors-1)))
    np.testing.assert_array_equal(frame.baseline,feat.baseline)
    table=pd.read_csv(SRC/'summary_2026.csv').set_index('model')
    for name in ['baseline','selected','scalar','full']:
        r=table.loc[name]; errors=frame[name]-expected
        rmse=np.linalg.norm(errors)/np.sqrt(len(errors))
        np.testing.assert_allclose([expected.sum(),frame[name].sum(),-errors.sum(),rmse,rmse],[r.observed,r.predicted,r.obs_minus_pred,r.claim_rmse,r.storm_rmse],rtol=1e-13)
        b=table.loc['baseline']
        assert bool(r.pass_all)==bool(abs(errors.sum())<b.absolute_gap-1.e-7 and rmse<=b.claim_rmse+1.e-7)
    (HERE/'later_audit.json').write_text(json.dumps(dict(status='PASS',n=len(frame),models=4,all_positive_named_ids_matched=True,
        original_labels_matched=True,all_issued_model_values_reproduced=True,all_dollar_sums_and_rmses_verified=True,
        independent_code_sha256=digest(Path(__file__)),score_receipt_sha256=digest(SRC/'score_receipt.json')),indent=2)+'\n')
    print('Passed independent Isaias verification:',len(frame),'claims.')

if __name__=='__main__':run()
