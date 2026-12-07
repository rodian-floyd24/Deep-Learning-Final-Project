"""Fit an intake-only claim gate for the frozen surge multiplier and replay storm-held-out development folds."""
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
HIST=PROJECT/'section4_storm_surge/evaluation'
EXT=PROJECT/'section4_surge_extension'
FORECAST=PROJECT/'section4_storm_surge/model/freeze.json'
RAW=['id','totalBuildingInsuranceCoverage','elevatedBuildingIndicator']
NAMES=['surge_upper_ft','log_no_rain_hybrid','log_nominal_building_coverage','elevated_building_indicator']
PENALTY=0.10

def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()

def make_features(frame):
    b=pd.to_numeric(frame.baseline,errors='raise').astype(float).to_numpy()
    assert np.all(np.isfinite(b)&(b>0))
    surge=pd.to_numeric(frame.surge_ft,errors='coerce').astype(float).to_numpy()
    coverage=pd.to_numeric(frame.totalBuildingInsuranceCoverage,errors='coerce').astype(float).to_numpy()
    logcov=np.full(len(coverage),np.nan)
    has=np.isfinite(coverage)&(coverage>0)
    logcov[has]=np.log(coverage[has])
    elev=frame.elevatedBuildingIndicator.astype('string').str.strip().str.lower().map(
        {'true':1.,'1':1.,'1.0':1.,'y':1.,'yes':1.,'false':0.,'0':0.,'0.0':0.,'n':0.,'no':0.}).astype(float).to_numpy()
    return np.column_stack([surge,np.log(b),logcov,elev])

def impute(x,medians,misscols):
    missing=~np.isfinite(x)
    filled=np.where(missing, medians, x)
    return np.column_stack([filled,missing[:,misscols].astype(float)])

def fit(development,factor):
    full_n=development.groupby('storm').id.size()
    gate=development.surge_ft.ge(6.)
    d=development.loc[gate].copy()
    b=d.baseline.to_numpy(dtype=float)
    weight=b*b/d.storm.map(full_n).to_numpy(dtype=float)
    weight/=weight.sum()
    adv=d.observed.to_numpy(dtype=float)/b-(1+factor)/2
    x=make_features(d)
    med=np.nanmedian(x,axis=0)
    assert np.isfinite(med).all()
    miss=np.flatnonzero((~np.isfinite(x)).any(axis=0))
    m=impute(x,med,miss)
    center=weight@m
    sigma=np.sqrt(weight@((m-center)**2))
    scale=np.where(sigma>1e-10,sigma,1.)
    z=(m-center)/scale
    intercept=float(weight@adv)
    y=adv-intercept
    lhs=z.T@(weight[:,None]*z)+PENALTY*np.eye(z.shape[1])
    beta=np.linalg.solve(lhs,z.T@(weight*y))
    # Independent augmented least-squares solution verifies dollar weighting and the frozen regression.
    sq=np.sqrt(weight)
    design=np.vstack((sq[:,None]*z,np.sqrt(PENALTY)*np.eye(z.shape[1])))
    oracle=np.linalg.lstsq(design,np.concatenate((sq*y,np.zeros(z.shape[1]))),rcond=None)[0]
    np.testing.assert_allclose(oracle,beta,rtol=1e-10,atol=1e-10)
    return dict(threshold_ft=6.,factor=factor,penalty=PENALTY,raw_names=NAMES,missing_feature_indices=miss.tolist(),
                feature_names=NAMES+[NAMES[i]+'_missing' for i in miss],medians=med.tolist(),weighted_center=center.tolist(),
                weighted_scale=scale.tolist(),intercept=intercept,coefficients=beta.tolist(),cohort_claims=len(development),cohort_storms=len(full_n),
                candidate_claims=len(d),candidate_storms=d.storm.nunique(),fit_storms=sorted(full_n.index),
                method='Unweighted within-feature medians from triggered fit rows. Means and variances after imputation use normalized b^2/n_storm weights. Log transforms use natural logs; nominal coverage <=0 or nonfinite is missing. Missing indicators are included when observed during fit. The intercept is unpenalized.')

def apply(frame,freeze):
    x=make_features(frame)
    m=impute(x,np.asarray(freeze['medians']),np.asarray(freeze['missing_feature_indices'],dtype=int))
    z=(m-np.asarray(freeze['weighted_center']))/np.asarray(freeze['weighted_scale'])
    score=freeze['intercept']+z@np.asarray(freeze['coefficients'])
    triggered=frame.surge_ft.ge(freeze['threshold_ft']).to_numpy()
    use=triggered & (score>0)
    b=frame.baseline.to_numpy(dtype=float)
    return pd.DataFrame(dict(score=np.where(triggered,score,np.nan),apply_uplift=use,prediction=np.where(use,b*freeze['factor'],b)),index=frame.index)

def development():
    paths=[HIST/(name+'_pairs.parquet') for name in ['training','validation','test']]+[EXT/'evaluation/pairs.parquet']
    paired=pd.concat([pd.read_parquet(p,columns=['id','storm','baseline','surge_ft','observed','storm_name']) for p in paths],ignore_index=True)
    assert paired.id.is_unique and paired.storm.str[-4:].astype(int).le(2024).all()
    sources=[PROJECT/'data/raw/claims.parquet',EXT/'source/claims.parquet']
    raw=[pd.read_parquet(p,columns=RAW) for p in sources]
    src=PROJECT/'section4_rainfall/claims'
    manifest=json.loads((src/'source/manifest.json').read_text())
    for page in manifest['feature_pages']:
        filename=src/page['file']
        assert sha(filename)==page['sha256']
        with gzip.open(filename,'rt') as file:
            rows=json.load(file)['NfipClaims']
        raw.append(pd.DataFrame.from_records(rows,columns=RAW))
    meta=pd.concat(raw,ignore_index=True)
    assert meta.id.is_unique
    d=paired.merge(meta,on='id',how='left',indicator=True,validate='one_to_one')
    assert d._merge.eq('both').all() and len(d)==len(paired) and d.id.is_unique
    return d.drop(columns='_merge'),paths+sources+[src/'source/manifest.json']

def summarize(d,scope):
    rows=[]
    refgap=refclaim=refstorm=None
    for arm in ['baseline','six_foot','claim_gate']:
        pred=d[arm]
        gap=d.observed.sum()-pred.sum()
        sq=(d.observed-pred)**2
        claim=float(np.sqrt(sq.mean()))
        storm=float(np.sqrt(sq.groupby(d.storm).mean().mean()))
        if arm=='baseline':refgap,refclaim,refstorm=abs(gap),claim,storm
        rows.append(dict(scope=scope,arm=arm,n=len(d),storms=d.storm.nunique(),triggered=int(d.surge_ft.ge(6).sum()),
                         raised=int(pred.gt(d.baseline).sum()),observed=d.observed.sum(),predicted=pred.sum(),gap=gap,
                         gap_reduction=refgap-abs(gap),claim_rmse=claim,storm_rmse=storm,
                         delta_claim_rmse=claim-refclaim,delta_storm_rmse=storm-refstorm,
                         joint_pass=bool(abs(gap)<refgap and claim<=refclaim and storm<=refstorm)))
    return rows

def main():
    d,paths=development()
    original=json.loads(FORECAST.read_text())
    factor=original['full_multiplier']
    assert factor==1.1377036499805193
    frozen=fit(d,factor)
    folds=[]
    for storm,hold in d.groupby('storm',sort=True):
        h=hold[['id','storm','storm_name','baseline','surge_ft','observed']].copy()
        crossfit=fit(d[d.storm.ne(storm)],factor)
        assert storm not in crossfit['fit_storms']
        h['claim_gate']=apply(hold,crossfit).prediction
        h['six_foot']=np.where(hold.surge_ft.ge(6),hold.baseline*factor,hold.baseline)
        folds.append(h)
    oof=pd.concat(folds,ignore_index=True)
    assert set(oof.id)==set(d.id) and oof.id.is_unique
    oof.to_parquet(HERE/'leave_one_storm_out.parquet',index=False)
    summary=summarize(oof,'All development storms')
    for storm,hold in oof.groupby('storm',sort=True):summary.extend(summarize(hold,storm))
    pd.DataFrame(summary).to_csv(HERE/'development_scores.csv',index=False)
    frozen.update(frozen_utc=datetime.now(timezone.utc).isoformat(),source_sha256={str(p.relative_to(PROJECT)):sha(p) for p in paths+[FORECAST,HERE.parent/'protocol.json',Path(__file__)]},
                  new_storm_data_read=False,data_2025_used=False,cv_oof_sha256=sha(HERE/'leave_one_storm_out.parquet'),
                  development_scores_sha256=sha(HERE/'development_scores.csv'))
    (HERE/'freeze.json').write_text(json.dumps(frozen,indent=2)+'\n')
    print(json.dumps({k:frozen[k] for k in ['cohort_claims','cohort_storms','candidate_claims','candidate_storms','intercept','coefficients']}),flush=True)
    print(pd.DataFrame(summary)[:3].to_string(index=False),flush=True)

if __name__=='__main__':main()
