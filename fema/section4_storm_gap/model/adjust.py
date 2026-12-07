"""Fit the historical intake adjustment, issue outcome-free forecasts, or apply a saved fit."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PILOT = PROJECT / 'section4_storm_modalities'
META = PROJECT / 'section4_rainfall/claims/prepared'
RELEASE = PROJECT / 'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
ROSTER = PILOT / 'claims/roster.parquet'
DESIGN = HERE / 'design.json'
COLUMNS = ['id','baseline','coverage_nominal','policyCount']
WEIGHTS = [0.,0.25,0.5,0.75,1.]
CELLS = ['multipolicy','coverage_missing','coverage_through_250k','coverage_over_250k']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def put(path,obj):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def attach(frame, predictors):
    require(predictors.id.is_unique and frame.id.is_unique, 'Duplicate IDs')
    ordered=predictors.set_index('id').loc[frame.id].reset_index()
    require(ordered.id.equals(frame.id), 'Key join changed order')
    return pd.concat([frame,ordered.drop(columns='id')],axis=1)


def cells(features, breaks):
    b=features.baseline.to_numpy(dtype=float)
    require(np.isfinite(b).all() and (b>0).all(), 'Invalid frozen forecast')
    cov=pd.to_numeric(features.coverage_nominal,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
    count=pd.to_numeric(features.policyCount,errors='coerce').to_numpy(dtype=float,na_value=np.nan)
    exposures=np.select([np.isfinite(count)&(count>1),~np.isfinite(cov)|(cov<0),cov<=250000],
                        CELLS[:3], default=CELLS[3])
    band=np.searchsorted(breaks,b,side='left')
    return np.array([f'{name}/{index+1}' for name,index in zip(exposures,band,strict=True)])


def estimate(frame):
    b=frame.baseline.to_numpy(float)
    y=frame.observed.to_numpy(float)
    require((np.isfinite(y)&(y>0)).all(), 'Invalid training severity')
    breaks=np.quantile(b,[1/3,2/3],method='linear').tolist()
    require(breaks[0]<breaks[1],'Duplicate baseline terciles')
    state={'baseline_tertiles':breaks,'cell_multiplier':{}}
    key=cells(frame,breaks)
    w=1./frame.groupby('storm').id.transform('size').to_numpy(float)
    audit=[]
    for exposure in CELLS:
        for band in (1,2,3):
            k=f'{exposure}/{band}'
            f=key==k
            if f.any():
                wc=w[f]
                effective=wc.sum()**2/np.dot(wc,wc)
                ratio=np.dot(wc,y[f])/np.dot(wc,b[f])
                factor=float(np.clip(1.+(ratio-1.)*effective/(effective+100.),.5,2.))
            else:
                effective,ratio,factor=0.,None,1.
            state['cell_multiplier'][k]=factor
            audit.append({'cell':k,'claims':int(f.sum()),'storms':frame.loc[f,'storm'].nunique(),
                          'effective_weight_count':effective,'observed_to_expected':ratio,'full_multiplier':factor})
    return state,pd.DataFrame(audit)


def apply(features,state):
    """features requires id/baseline/coverage_nominal/policyCount. Return both scored variants."""
    require(set(features.columns)==set(COLUMNS),'Supply only whitelisted contract fields and frozen baseline')
    require(features.id.notna().all() and features.id.is_unique,'Missing/duplicate ID')
    keys=cells(features,state['baseline_tertiles'])
    ratios=np.asarray([state['cell_multiplier'][k] for k in keys])
    b=features.baseline.to_numpy(dtype=float)
    weight=state['selected_weight']
    return pd.DataFrame({'id':features.id,'baseline':b,'cell':keys,'full_multiplier':ratios,
                         'selected':b*(1+weight*(ratios-1)),'full':b*ratios})


def metrics(frame,pred):
    y=frame.observed.to_numpy(float)
    e=(pred-y)**2
    storm=pd.Series(e,index=frame.index).groupby(frame.storm).mean()
    gap=y.sum()-pred.sum()
    return dict(n=len(frame),storms=len(storm),abs_gap=abs(gap),obs_minus_pred=gap,
                predicted=pred.sum(),observed=y.sum(),claim_rmse=np.sqrt(e.mean()),storm_rmse=np.sqrt(storm.mean()))


def pilot_rows(test):
    path=PILOT/'inputs'/('test_features.npz' if test else 'development.npz')
    receipt=read(PILOT/'inputs/receipt.json')
    require(digest(path)==receipt['sha256']['inputs/'+path.name],'Changed pilot inputs')
    with np.load(path,allow_pickle=False) as a:
        require(('y' not in a.files)==test,'Unexpected target access')
        frame=pd.DataFrame({k:a[k] for k in ('id','storm','split','baseline')})
        if not test:
            frame['observed']=a['y']
    require(frame.id.is_unique and frame.id.notna().all(),'Duplicate or missing IDs')
    require(set(frame.split)==({'test'} if test else {'train','validation'}),'Wrong partition')
    return frame, path


def assert_chronology(frame):
    dates=pd.read_parquet(ROSTER,columns=['id','split','open_date','loss_date','storm_id']).set_index('id').loc[frame.id].reset_index()
    np.testing.assert_array_equal(frame.storm,dates.storm_id)
    np.testing.assert_array_equal(frame.split,dates.split)
    opening=pd.to_datetime(dates.open_date); loss=pd.to_datetime(dates.loss_date)
    require((opening>=loss).all(),'Ambiguous claim chronology')
    for group,lo,hi in [('train',2011,2018),('validation',2019,2020),('test',2021,2024)]:
        mask=frame.split.eq(group)
        require(loss[mask].dt.year.between(lo,hi).all(),'Loss outside partition')
        if group!='test':
            require(opening[mask].dt.year.le(hi).all(),'Development opening after freeze period')


def prior_meta(names):
    manifest=read(META/'development_manifest.json')
    parts=[]; hashes={}
    for name in names:
        path=META/f'metadata_{name}.parquet'
        require(digest(path)==manifest[name]['file_sha256'],'Historical metadata changed')
        hashes[str(path.relative_to(PROJECT))]=digest(path)
        parts.append(pd.read_parquet(path,columns=['id','coverage_nominal','policyCount']))
    return pd.concat(parts,ignore_index=True),hashes


def fit():
    require(not (HERE/'freeze.json').exists(),'Fit already frozen')
    frame,path=pilot_rows(False)
    assert_chronology(frame)
    meta,hashes=prior_meta(['train','validation'])
    frame=attach(frame,meta)
    tr=frame[frame.split.eq('train')].reset_index(drop=True)
    va=frame[frame.split.eq('validation')].reset_index(drop=True)
    require(set(tr.storm).isdisjoint(va.storm),'Overlapping fit and validation storms')
    state,audit=estimate(tr)
    state['selected_weight']=1.
    candidate=apply(va[COLUMNS],state)
    b=candidate.baseline.to_numpy()
    ratios=candidate.full_multiplier.to_numpy()
    rows=[dict(weight=w,**metrics(va,b*(1.+w*(ratios-1.)))) for w in WEIGHTS]
    base=rows[0]
    for r in rows:
        r['rmse_feasible']=bool(r['claim_rmse']<=base['claim_rmse'] and r['storm_rmse']<=base['storm_rmse'])
    best=min((r for r in rows if r['rmse_feasible']),key=lambda r:(r['abs_gap'],r['weight']))
    state['selected_weight']=best['weight']
    for name,src in [('validation',va),('training',tr)]:
        output=apply(src[COLUMNS],state)
        output['storm']=src.storm
        output['observed']=src.observed
        output.to_parquet(HERE/f'{name}_forecasts.parquet',index=False)
    pd.DataFrame(rows).to_csv(HERE/'validation_selection.csv',index=False)
    audit.to_csv(HERE/'training_cells.csv',index=False)
    outputs=['training_forecasts.parquet','validation_forecasts.parquet','training_cells.csv','validation_selection.csv']
    hashes.update({str(p.relative_to(PROJECT)):digest(p) for p in [path,ROSTER,DESIGN,Path(__file__)]})
    state.update(frozen_utc=now(), fit_storms=sorted(tr.storm.unique()),validation_storms=sorted(va.storm.unique()),
                 fit_claims=len(tr),validation_claims=len(va),fit_inputs_sha256=hashes,
                 files_sha256={f:digest(HERE/f) for f in outputs},test_outcomes_accessed=False)
    put(HERE/'freeze.json',state)
    print('Frozen blend',state['selected_weight'],'validation selection',pd.DataFrame(rows).to_string(index=False))


def verify_freeze():
    model=read(HERE/'freeze.json')
    for name,expected in model['fit_inputs_sha256'].items():
        require(digest(PROJECT/name)==expected,'Fit input changed: '+name)
    for name,expected in model['files_sha256'].items():
        require(digest(HERE/name)==expected,'Fit output changed: '+name)
    return model


def test_metadata():
    h=RELEASE/'data/processed/cohort.parquet'
    expected={p:v for v,p in [x.split(maxsplit=1) for x in (RELEASE/'SHA256SUMS').read_text().splitlines()]}
    require(digest(h)==expected['data/processed/cohort.parquet'],'Original historical data identity mismatch')
    old=pd.read_parquet(h,columns=['id','totalBuildingInsuranceCoverage','policyCount'],
                        filters=[('loss_year','>=',2021),('loss_year','<=',2023)]).rename(columns={'totalBuildingInsuranceCoverage':'coverage_nominal'})
    fresh=META/'metadata_fresh.parquet'
    manifest=read(META/'fresh_manifest.json')
    require(manifest['loss_year']==2024 and digest(fresh)==manifest['metadata']['file_sha256'],'2024 metadata mismatch')
    current=pd.read_parquet(fresh,columns=['id','coverage_nominal','policyCount'])
    return pd.concat([old,current],ignore_index=True),[h,fresh]


def issue():
    model=verify_freeze()
    require(not (HERE/'test_forecast_receipt.json').exists(),'Forecasts already issued')
    frame,path=pilot_rows(True)
    assert_chronology(frame)
    require(set(frame.storm).isdisjoint(set(model['fit_storms']+model['validation_storms'])),'Test storm overlap')
    meta,source=test_metadata()
    features=attach(frame,meta)
    out=apply(features[COLUMNS],model)
    out['storm']=frame.storm
    out.to_parquet(HERE/'test_forecasts.parquet',index=False)
    assert out.equals(pd.read_parquet(HERE/'test_forecasts.parquet'))
    put(HERE/'test_forecast_receipt.json',dict(forecast_sha256=digest(HERE/'test_forecasts.parquet'),
        freeze_sha256=digest(HERE/'freeze.json'), input_sha256={str(p.relative_to(PROJECT)):digest(p) for p in [path,*source]},
        n=len(out),storms=sorted(out.storm.unique()),columns=list(out),feature_only=True,issued_utc=now()))
    print('Committed 2021–24 forecasts',len(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','issue','apply'])
    parser.add_argument('--features',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.action=='apply':
        require(args.features is not None and args.output is not None,'Pass --features and --output')
        require(not args.output.exists(),'Destination already exists')
        model=verify_freeze()
        apply(pd.read_parquet(args.features),model).to_parquet(args.output,index=False)
    else:
        {'fit':fit,'issue':issue}[args.action]()
