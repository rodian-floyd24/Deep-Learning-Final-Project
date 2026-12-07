"""Reconstruct the six-foot rule’s dollar and squared-error changes using historical development cases."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from severity_gate import predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'section4_surge_extension'
sys.path.insert(0, str(ROOT))
from src.preprocess import occupancy_group


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(frame, gated=False):
    y = frame.observed.to_numpy()
    p = frame.baseline.to_numpy()
    pred = frame['height_gate' if gated else 'adjusted'].to_numpy()
    d = pred-p
    residual = y-p
    # The uplift penalty is always nonnegative. The cross term measures how much
    # of the initial error is aligned with the incremental prediction.
    penalty = np.dot(d, d)
    cross = 2*np.dot(d, residual)
    change = penalty-cross
    old_sse = np.dot(residual,residual)
    new_sse = np.dot(y-pred,y-pred)
    np.testing.assert_allclose(change,new_sse-old_sse,rtol=1e-12,atol=.08)
    moved = d>0
    won = moved&(residual>d/2)
    lost = moved&(residual<d/2)
    tied = moved&~(won|lost)
    return dict(claims=len(frame),n_heights=frame.surge_ft.nunique(),local_cutoffs=frame.context_id.nunique() if 'context_id' in frame else None,
        n_raised=int(moved.sum()),n_helped=int(won.sum()),n_hurt=int(lost.sum()),n_tied_among_moved=int(tied.sum()),
        n_original_underpredictions=int((residual>0).sum()),observed=y.sum(),baseline=p.sum(),adjusted=pred.sum(),
        original_gap=residual.sum(),signed_gap_after=(y-pred).sum(),absolute_gap_closed=abs(residual.sum())-abs((y-pred).sum()),
        mean_observed=y.mean(),mean_baseline=p.mean(),mean_residual=residual.mean(),
        dollars_added=d.sum(),uplift_squared_penalty=penalty,residual_alignment_cross_term=cross,
        sse_change=change,baseline_rmse=np.sqrt(old_sse/len(y)),adjusted_rmse=np.sqrt(new_sse/len(y)),
        rmse_change=np.sqrt(new_sse/len(y))-np.sqrt(old_sse/len(y)),
        weighted_observed_to_baseline_ratio=np.dot(p,y)/np.dot(p,p))


def survey(frame, col, cats, scope, gated=False):
    rows=[]
    for storm,sub in frame.groupby('storm_name'):
        for name in cats:
            subset=sub if col is None else sub[sub[col].eq(name)]
            if len(subset):
                rows.append(dict(storm=storm,scope=scope,group=name,**metrics(subset,gated)))
    return rows


def main():
    path=PREVIOUS/'evaluation/pairs.parquet'
    source=PREVIOUS/'source/claims.parquet'
    spec=json.loads((HERE/'freeze.json').read_text())
    a=spec['full_multiplier']-1
    prev_receipt=json.loads((PREVIOUS/'evaluation/scores_receipt.json').read_text())
    assert prev_receipt['paired_sha256']==sha(path)
    source_receipt=json.loads((PREVIOUS/'source/receipt.json').read_text())
    assert source_receipt['inputs_sha256']==sha(source)
    d=pd.read_parquet(path)
    assert set(d.storm_name)=={'Ida','Beryl','Ophelia'} and set(d.yearOfLoss)=={2021,2023,2024}
    np.testing.assert_array_equal(d.adjusted,np.where(d.surge_ft.ge(6),d.baseline*spec['full_multiplier'],d.baseline))
    d['height_gate']=predict(d.baseline,d.surge_ft)
    # Nominal limit, occupancy and opening lag are intake descriptors. Fixed categories
    # keep the diagnosis descriptive without optimizing a gate over the case mix.
    intake_cols=['id','dateOfLoss','openDate','totalBuildingInsuranceCoverage','occupancyType','ratedFloodZone']
    intake=pd.read_parquet(source,columns=intake_cols)
    case=d.merge(intake,on='id',validate='one_to_one')
    assert len(case)==len(d)
    lag=(pd.to_datetime(case.openDate,utc=True)-pd.to_datetime(case.dateOfLoss,utc=True)).dt.days
    assert lag.ge(0).all()
    case['lag']=np.select([lag.eq(0),lag.eq(1)],['Same day','Next day'],default='Two or more days')
    case['occupancy']=case.occupancyType.map(occupancy_group)
    zone=case.ratedFloodZone.astype('string').str.strip().str.upper().fillna('')
    case['zone']=np.select([zone.str.startswith('V'),zone.str.startswith('A'),zone.str.startswith('X')],['V zones','A zones','X zones'],default='Other or missing')
    case['height_band']=np.select([case.surge_ft.isna(),case.surge_ft.lt(6),case.surge_ft.lt(9)],['No matched height','Below 6 ft','6 to under 9 ft'],default='9 ft or greater')
    case['coverage']=pd.cut(pd.to_numeric(case.totalBuildingInsuranceCoverage,errors='coerce'),
                            bins=[0,100000,250000,np.inf],right=True,include_lowest=True,labels=['Up to $100,000','Over $100,000 to $250,000','Over $250,000']).astype('string').fillna('Unavailable')
    t=case[case.triggered]
    summary=survey(case,None,['All claims'],'Previous cohort')+survey(t,None,['Raised by original rule'],'Triggered')
    summary.extend(survey(case,'height_band',['No matched height','Below 6 ft','6 to under 9 ft','9 ft or greater'],'Forecast band'))
    summary.extend(survey(case,None,['All claims'],'Nine-foot rule retrospective',gated=True))
    pd.DataFrame(summary).to_csv(HERE/'diagnosis.csv',index=False)
    groups=[]
    for c in ['zone','occupancy','lag','coverage']:
        groups.extend(survey(t,c,sorted(t[c].unique()),c))
    pd.DataFrame(groups).to_csv(HERE/'intake_subgroups.csv',index=False)
    # Florida storms used to fit the original multiplier supply an external check on
    # the mechanism. Retain every storm and report both depth bands whether favorable or not.
    trainpath=ROOT/'section4_storm_surge/evaluation/training_pairs.parquet'
    tr=pd.read_parquet(trainpath).rename(columns={'full':'adjusted'})
    tr['height_gate']=predict(tr.baseline,tr.surge_ft)
    tr['height_band']=np.select([tr.surge_ft.isna(),tr.surge_ft.lt(6),tr.surge_ft.lt(9)],['No matched height','Below 6 ft','6 to under 9 ft'],default='9 ft or greater')
    out=survey(tr,'height_band',['6 to under 9 ft','9 ft or greater'],'Original Florida training storms')
    pd.DataFrame(out).to_csv(HERE/'florida_development.csv',index=False)
    data_sha={str(f.relative_to(ROOT)):sha(f) for f in [path,source,trainpath,HERE/'freeze.json',Path(__file__)]}
    out_sha={s:sha(HERE/s) for s in ['diagnosis.csv','intake_subgroups.csv','florida_development.csv']}
    (HERE/'diagnosis_receipt.json').write_text(json.dumps(dict(status='PASS',input_sha256=data_sha,output_sha256=out_sha,
        n=len(d),triggered=len(t),ratio_for_individual_gain=1+a/2,new_evaluation_payments_read=False,
        signed_gap='observed minus predicted',sse_change='sum of incremental forecast squared minus twice incremental forecast times original residual; negative improves'),indent=2)+'\n')


if __name__=='__main__':
    main()
