"""Issue the frozen arms, then retrieve only eligible event outcomes and score all arms."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from prepare import EVENT, HERE, QUERY, ROOT, release
from section4_surge_gate.claim_rule.model import apply
from section4_surge_gate.rule.severity_gate import predict
sys.path.insert(0,str(ROOT/'section4_surge_gate/evaluation'))
from score import summarize

SCORE_CUTOFF = "2024-11-16T00:00:00Z"
SOURCE = HERE/'claims.parquet'
PREDICTIONS = HERE/'issued.parquet'
ISSUE = HERE/'issue.json'
ARMS = ['baseline','six_foot','height_gate','claim_gate']
FROZEN = [ROOT/p for p in [
    'section4_surge_gate/claim_rule/freeze.json',
    'section4_surge_gate/rule/freeze.json',
    'section4_storm_surge/model/freeze.json',
]]
ARCHIVE = HERE/'archive'


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(payload,indent=2)+'\n')
    temp.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def issue():
    receipt=read(HERE/'feature_receipt.json')
    hybrid=read(HERE/'baseline.json')
    weather=read(ARCHIVE/'receipt.json')
    assert receipt['payment_amounts_read'] is False
    assert hybrid['outcome_columns_read'] is False and hybrid['no_refit']
    assert weather['status']=='PASS'
    assert receipt['claims_sha256']==hybrid['input_sha256']==release.sha(SOURCE)
    assert hybrid['output_sha256']==release.sha(HERE/'baseline.parquet')
    assert all(release.sha(ARCHIVE/name)==digest for name,digest in weather['files'].items())
    grid=pd.read_csv(HERE/'keys.csv')
    assert receipt['keys_sha256']==release.sha(HERE/'keys.csv')
    assert set(grid.cutoff_utc)==set(pd.read_csv(HERE/'inputs/context_keys.csv').cutoff_utc)
    features=pd.read_parquet(SOURCE,columns=[
        'id','storm','storm_name','maturity_days','yearOfLoss','cutoff_utc','county_fips',
        'totalBuildingInsuranceCoverage','elevatedBuildingIndicator'])
    d=features.merge(pd.read_parquet(HERE/'baseline.parquet'),on='id',validate='one_to_one')
    assert len(d)==len(features)==receipt['eligible']
    segments=pd.read_csv(ARCHIVE/'segments.csv')
    active=pd.read_csv(ARCHIVE/'active_forecasts.csv')
    ranges=active[['advisory_id','cutoff_utc']].merge(segments[['advisory_id','upper_ft']],on='advisory_id',validate='many_to_many')
    maxima=ranges.groupby('cutoff_utc').upper_ft.max()
    # This is a basin-wide upper envelope, not a county-level forecast. Using the largest
    # verified segment on each date can only overstate eligibility under any county match.
    # Equality with the missing-local-input fallback proves decisions for every possible match.
    assert maxima.max()<6
    d['basin_upper_envelope_ft']=d.cutoff_utc.map(maxima)
    claim,upper,original=map(read,FROZEN)
    assert EVENT not in claim['fit_storms']
    factor=original['full_multiplier']
    assert factor==claim['factor']==upper['full_multiplier']==1.1377036499805193
    for height in (d.basin_upper_envelope_ft, np.full(len(d),np.nan)):
        d['surge_ft']=height
        d['six_foot']=np.where(d.surge_ft.ge(6),d.baseline*factor,d.baseline)
        d['height_gate']=predict(d.baseline,d.surge_ft)
        d['claim_gate']=apply(d,claim).prediction
        assert d[['six_foot','height_gate','claim_gate']].eq(d.baseline,axis=0).all().all()
    d['promotable']=False
    provenance=[HERE/'protocol.md',HERE/'feature_receipt.json',HERE/'baseline.json',ARCHIVE/'receipt.json',*FROZEN,Path(__file__)]
    if ISSUE.exists():
        assert d.equals(pd.read_parquet(PREDICTIONS))
        assert read(ISSUE)['predictions_sha256']==release.sha(PREDICTIONS)
        return
    assert not (HERE/'payments').exists() and not (HERE/'pairs.parquet').exists()
    d.to_parquet(PREDICTIONS,index=False)
    write(ISSUE,dict(
        issued_utc=stamp(), eligible=len(d), max_basin_upper_ft=float(maxima.max()),
        active_storms=sorted(active.storm_id.unique()), cutoff_count=int(d.cutoff_utc.nunique()),
        dates_with_numeric_verified_ranges=sorted(maxima.index), predictions_sha256=release.sha(PREDICTIONS),
        selected=0, payout_amounts_read=False, adjustment_factor=factor, stage='retrospective pre-score issue',
        method='All arm predictions equal baseline for any permissible county matching. The full Atlantic verified upper envelope never reaches six feet.',
        sources={str(p.relative_to(ROOT)):release.sha(p) for p in provenance},
    ))


def score():
    issue_receipt=read(ISSUE)
    assert issue_receipt['predictions_sha256']==release.sha(PREDICTIONS)
    assert all(release.sha(ROOT/name)==digest for name,digest in issue_receipt['sources'].items())
    features=read(HERE/'feature_receipt.json')
    assert features['release']==release.api.signature()
    issued=pd.read_parquet(PREDICTIONS)
    q=QUERY+f" and openDate le '{SCORE_CUTOFF}'"
    rows,total,page=release.load_page('payments',q,['id','amountPaidOnBuildingClaim','asOfDate'],0)
    assert features['release']==release.api.signature()
    y=pd.DataFrame(rows)
    assert total==len(y)==len(issued)==issue_receipt['eligible']==625
    assert y.id.is_unique and set(y.id)==set(issued.id)
    assert release.date(y.asOfDate).eq(pd.Timestamp(release.ASOF,tz='UTC')).all()
    cpipath=ROOT/'data/raw/cpi_annual.csv'
    cpi=pd.read_csv(cpipath).set_index('year').cpi
    d=issued.merge(y[['id','amountPaidOnBuildingClaim']],on='id',validate='one_to_one')
    d['observed']=d.amountPaidOnBuildingClaim * (cpi.loc[2025] / d.yearOfLoss.map(cpi))
    assert d.observed.gt(0).all() and d.yearOfLoss.eq(2024).all()
    pairs=HERE/'pairs.parquet'
    d.to_parquet(pairs,index=False)
    metrics=pd.DataFrame(summarize(d,'Potential Tropical Cyclone Eight, North Carolina'))
    assert metrics.arm.tolist()==ARMS and metrics.storms.eq(1).all()
    np.testing.assert_allclose(metrics.claim_rmse,metrics.storm_rmse,rtol=1e-14)
    assert metrics.raised.eq(0).all() and not metrics.joint_pass.any()
    dest=HERE/'scores.csv'
    metrics.to_csv(dest,index=False)
    write(HERE/'score_receipt.json',dict(
        scored_utc=stamp(), outcome_query=q, target_source_page=page, outcome_rows=len(d),
        target='positive observed building payment, restated in 2025 CPI-U USD',
        cpi_sha256=release.sha(cpipath), issue_sha256=release.sha(ISSUE), score_sha256=release.sha(dest),
        pairs_sha256=release.sha(pairs), model_retuned=False, scored_loss_year=2024,
    ))
    print(metrics.to_string(index=False))


if __name__=='__main__':
    argument=argparse.ArgumentParser()
    argument.add_argument('stage',choices=['issue','score'])
    command=argument.parse_args().stage
    {'issue':issue,'score':score}[command]()
