"""Fit twelve matched NFIP severity models and predict a separate feature-only cohort."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor
from torch import nn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
sys.path.insert(0, str(PROJECT))
from section4_followup.linear_control.experiment import fit as fit_linear
from section4_followup.gamma_residual.experiment import metrics
from section4_followup.policy_features.experiment import CONDO_CODES
from section3.benchmark_models import scores

RELEASE = PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
MATRICES = RELEASE/'data/processed'
DESIGN_PATH = HERE/'design.json'
ARM_COLUMNS = {'none': [], '24h': ['rain24_mm'], '72h': ['rain72_mm'], '24h_72h':['rain24_mm','rain72_mm']}
FAMILIES = ('gamma','hybrid','adjustment')
POLICY_COLUMNS = ['log_gamma','log_coverage','log_policy_count','count_unavailable',
                  'condo_U','condo_A','condo_H','condo_L','condo_unknown']
REQUIRED_META = ['id','loss_year','dateOfLoss','openDate','countyCode','asOfDate','coverage_nominal',
                 'policyCount','condominiumCoverageTypeCode','intake_valid']
REQUIRED_RAIN = ['id','split','rain24_mm','rain72_mm','rain_eligible']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def ordered(frame, ids, name):
    req = frame.id
    require(req.notna().all() and req.is_unique and len(req)==len(ids) and pd.Index(ids).isin(req).all(),
            'ID set differs for '+name)
    return frame.set_index('id').loc[ids].reset_index()


def cohort_rows(ids, meta, rain, split):
    require(pd.Index(ids).is_unique, 'Repeated source ID')
    meta = ordered(meta,ids,'metadata '+split)
    rain = ordered(rain,ids,'rain '+split)
    require(rain.split.eq(split).all(), 'Unexpected rain split in '+split)
    for series in (meta.intake_valid,rain.rain_eligible):
        require(pd.api.types.is_bool_dtype(series.dtype) and series.notna().all(), 'Invalid coverage flag')
    valid_intake = meta.intake_valid.to_numpy(bool)
    weather_ok = rain.rain_eligible.to_numpy(bool)
    values = rain[['rain24_mm','rain72_mm']].to_numpy(float)
    finite = np.isfinite(values).all(axis=1)
    positive = (values >= 0.).all(axis=1)
    nested = values[:,1] + 1.e-8 >= values[:,0]
    require(np.all(finite[weather_ok] & positive[weather_ok] & nested[weather_ok]),
            'Eligible weather lacks valid nested accumulations')
    opened=pd.to_datetime(meta.openDate,errors='raise')
    dates=pd.to_datetime(meta.dateOfLoss,errors='raise')
    asof=pd.to_datetime(meta.asOfDate,errors='raise')
    expected=opened.notna() & dates.notna() & opened.ge(dates) & opened.le(asof)
    require(np.array_equal(expected,valid_intake),'Source intake date validity mismatch')
    timing=np.ones(len(ids),dtype=bool)
    if split=='train': timing=opened.lt(pd.Timestamp('2019-01-01')).to_numpy()
    if split=='validation': timing=opened.lt(pd.Timestamp('2024-01-01')).to_numpy()
    mask = valid_intake & timing & weather_ok
    require(mask.any(),'No common intake-valid complete weather cases for '+split)
    denom = {'eligible_positive_claims':len(ids),'intake_valid':int(valid_intake.sum()),
             'rain_eligible':int(weather_ok.sum()),'common_records':int(mask.sum()),
             'excluded_intake_invalid':int((~valid_intake).sum()),
             'excluded_intake_after_training_or_development':int((valid_intake & ~timing).sum()),
             'eligible_before_weather':int((valid_intake & timing).sum()),
             'excluded_weather_after_intake_check':int((valid_intake & timing & ~weather_ok).sum())}
    return mask, meta.loc[mask].reset_index(drop=True), rain.loc[mask].reset_index(drop=True), denom


def load_split(split, claims_dir, rain_dir, with_y=False):
    require(split in ('train','validation','fresh'), 'Invalid split')
    require(not with_y or split in ('train','validation'), 'Fresh targets unavailable through model entry point')
    base = claims_dir if split=='fresh' else MATRICES
    paths={f'{name}_{split}.npy':base/f'{name}_{split}.npy' for name in ['id','X','X_classical']}
    if with_y:
        paths[f'y_{split}.npy']=base/f'y_{split}.npy'
    meta_file=f'metadata_{split}.parquet'
    rain_file=f'claims_{split}.parquet'
    paths[meta_file]=claims_dir/meta_file
    paths[rain_file]=rain_dir/rain_file
    ids=np.load(paths[f'id_{split}.npy'],allow_pickle=False)
    m=pd.read_parquet(paths[meta_file],columns=REQUIRED_META)
    w=pd.read_parquet(paths[rain_file],columns=REQUIRED_RAIN)
    mask,m,w,denom=cohort_rows(ids,m,w,split)
    if split=='train': require(m.loss_year.between(2000,2018).all(),'Training year mismatch')
    if split=='validation': require(m.loss_year.between(2019,2020).all(),'Validation year mismatch')
    if split=='fresh': require(m.loss_year.eq(2024).all(),'Fresh year mismatch')
    neural=np.load(paths[f'X_{split}.npy'],mmap_mode='r',allow_pickle=False)
    classic=np.load(paths[f'X_classical_{split}.npy'],mmap_mode='r',allow_pickle=False)
    require(neural.shape==(len(ids),115) and classic.shape==(len(ids),108), 'Feature matrix shape mismatch')
    require(np.isfinite(neural).all() and np.isfinite(classic).all(),'Nonfinite released features')
    inputs={name:sha(path) for name,path in paths.items()}
    if split in ('train','validation'):
        committed={path:s for s,path in [line.split('  ',1) for line in (RELEASE/'SHA256SUMS').read_text().splitlines()]}
        for name, digest in inputs.items():
            if name.endswith('.npy'):
                require(committed['data/processed/'+name]==digest,'Release SHA mismatch: '+name)
    if split=='fresh':
        manifest_file='fresh_manifest.json'
        manifest=read_json(claims_dir/manifest_file)
        require(manifest['loss_year']==2024 and manifest['source_snapshot'].startswith('2026-11-16'),
                'Unexpected fresh claims snapshot')
        require(all(manifest['input_sha256'][key]==digest for key,digest in inputs.items() if key.endswith('.npy')),
                'Prepared fresh feature identities differ')
        meta_expected=manifest['metadata']['file_sha256']
    else:
        manifest_file='development_manifest.json'
        meta_expected=read_json(claims_dir/manifest_file)[split]['file_sha256']
    require(inputs[meta_file]==meta_expected, 'Prepared metadata differs from receipt for '+split)
    inputs[manifest_file]=sha(claims_dir/manifest_file)
    y=None
    if with_y:
        array=np.load(paths[f'y_{split}.npy'],allow_pickle=False)
        require(array.shape==(len(ids),) and np.isfinite(array).all() and (array>0.).all(), 'Invalid development target')
        y=array[mask]
    return dict(ids=ids[mask],meta=m,rain=w,X=np.ascontiguousarray(neural[mask],dtype=np.float32),
                classical=np.ascontiguousarray(classic[mask],dtype=float),y=y,source_digests=inputs,denom=denom)


def nominal_values(part):
    coverage=pd.to_numeric(part['meta'].coverage_nominal,errors='raise').to_numpy(float)
    require(np.all(~np.isfinite(coverage) | (coverage>=0.)),'Negative nominal building coverage')
    return np.where(np.isfinite(coverage),np.log1p(coverage),np.nan)


def coverage_parameters(part):
    logs=nominal_values(part)
    median=float(np.nanmedian(logs))
    require(np.isfinite(median),'No training nominal coverage')
    values=np.where(np.isfinite(logs),logs,median)
    schemas={k:pd.read_csv(RELEASE/'tables'/s).feature.tolist() for k,s in
                [('neural','output_schema.csv'),('classical','classical_output_schema.csv')]}
    idx={k:names.index('coverage_2025_log1p_standardized') for k,names in schemas.items()}
    for names in schemas.values():
        require(sum('coverage' in col.lower() for col in names)==1,'Review all coverage-related columns before use')
    return dict(log1p_median=median,log1p_mean=float(values.mean()),log1p_sd=float(values.std()) or 1.,
                replaced_indices=idx,feature_name='coverage_nominal_log1p_standardized',
                released_schema_sha256={s:sha(RELEASE/'tables'/s) for s in ('output_schema.csv','classical_output_schema.csv')})


def replace_coverage(part,params):
    values=nominal_values(part)
    imputed=np.where(np.isfinite(values),values,params['log1p_median'])
    encoded=((imputed-params['log1p_mean'])/params['log1p_sd']).astype(np.float32)
    part['X'][:,params['replaced_indices']['neural']]=encoded
    part['classical'][:,params['replaced_indices']['classical']]=encoded


def base_support(part):
    support={}
    for key,filename in [('X','output_schema.csv'),('classical','classical_output_schema.csv')]:
        values=part[key]
        names=pd.read_csv(RELEASE/'tables'/filename).feature.tolist()
        require(len(names)==values.shape[1],'Column labels are inconsistent with base data')
        names=[n.replace('coverage_2025_log1p_standardized','coverage_nominal_log1p_standardized') for n in names]
        const=np.flatnonzero(np.ptp(values,axis=0)==0)
        support[key]={'width':len(names),'constant_count':len(const),'active_count':len(names)-len(const),
                      'constant_columns':[dict(index=int(k),name=names[k],value=float(values[0,k])) for k in const]}
    return support


def pin_to_training_support(part,support):
    for key in ('X','classical'):
        require(part[key].shape[1]==support[key]['width'],'Base width differs from training')
        for column in support[key]['constant_columns']:
            part[key][:,column['index']]=column['value']


def rain_transform(split, params):
    names=params['active']
    if not names: return np.empty((len(split['ids']),0),dtype=float)
    raw=np.log1p(split['rain'][names].to_numpy(float))
    return (raw-np.asarray(params['centers']))/np.asarray(params['scales'])


def rain_parameters(split, fields):
    if not fields: return {'active':[],'centers':[],'scales':[]}
    proposed=np.log1p(split['rain'][fields].to_numpy(float))
    active=proposed.std(axis=0)>1.e-12
    return {'active':[n for n,k in zip(fields,active) if k], 'centers':proposed[:,active].mean(axis=0).tolist(),
            'scales':proposed[:,active].std(axis=0).tolist()}


def inputs(part, params):
    rain=rain_transform(part,params)
    weather_net=np.zeros((len(rain),2),dtype=np.float32)
    for i,name in enumerate(params['active']):
        weather_net[:,['rain24_mm','rain72_mm'].index(name)]=rain[:,i]
    classic=np.column_stack((part['classical'],rain)) if rain.shape[1] else part['classical']
    return classic,np.column_stack((part['X'],weather_net)),rain


def policy_features(part, gamma):
    cov=pd.to_numeric(part['meta'].coverage_nominal,errors='coerce').to_numpy(float)
    cov=np.where(cov>=0.,np.log1p(np.maximum(0.,cov)),np.nan)
    count=pd.to_numeric(part['meta'].policyCount,errors='coerce').to_numpy(float)
    valid=np.isfinite(count)&(count>=1)
    count=np.log(np.where(valid,count,1.))
    code=part['meta'].condominiumCoverageTypeCode.astype('string').fillna('').str.strip().str.upper()
    return np.column_stack([np.log(gamma),cov,count,(~valid).astype(float),
                            *[code.eq(k).astype(float) for k in CONDO_CODES[1:]],(~code.isin(CONDO_CODES)).astype(float)])


def adjust_matrix(base, rain, fit=None):
    x=base.copy()
    if fit is None:
        med=np.nanmedian(x[:,:3],axis=0)
        require(np.isfinite(med).all(),'No training support for continuous policy input')
        first=np.where(np.isfinite(x[:,:3]),x[:,:3],med)
        mean=first.mean(axis=0)
        sd=first.std(axis=0)
        fit={'medians':med.tolist(),'centers':mean.tolist(),'scales':np.where(sd>1e-12,sd,1.).tolist()}
    x[:,:3]=(np.where(np.isfinite(x[:,:3]), x[:,:3], fit['medians'])-fit['centers'])/fit['scales']
    x=np.column_stack((x,rain))
    if 'active' not in fit:
        fit['active']=np.flatnonzero(np.ptp(x,axis=0)>1e-12).tolist()
    x=np.column_stack((np.ones(len(x)),x[:,fit['active']]))
    require(np.isfinite(x).all(),'Nonfinite linear design')
    return x,fit


class Hybrid(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.hidden=nn.Linear(width,8)
        self.output=nn.Linear(8,1)
        self.bound=np.log(2.)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,x):
        return self.bound*torch.tanh(self.output(torch.tanh(self.hidden(x))).squeeze(1))


def neural_predict(net, x, gamma):
    with torch.inference_mode():
        correction=net(torch.from_numpy(x)).numpy().astype(float)
    return gamma*np.exp(correction)


def fit_hybrid(train, validation, x, vx, g, vg, path, arm):
    seed=42
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=Hybrid(x.shape[1])
    tx=torch.from_numpy(x)
    y=train['y']
    scale=float(y.mean())
    ty=torch.from_numpy((y/scale).astype(np.float32))
    anchor=torch.from_numpy((g/scale).astype(np.float32))
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    steps=0; best_step=0; best_rmse=float('inf'); history=[]
    per_epoch=(len(y)+511)//512

    def evaluate():
        nonlocal best_step,best_rmse
        pred=neural_predict(net,vx,vg)
        if steps==0: np.testing.assert_array_equal(pred,vg)
        row=metrics(validation['y'],pred)
        if row['rmse'] < best_rmse:
            best_step=steps;best_rmse=row['rmse']
            torch.save(net.state_dict(),path)
        history.append(dict(arm=arm,update=steps,**row))

    evaluate()
    for epoch in range(1,26):
        for ix in torch.randperm(len(y),generator=gen).split(512):
            delta=net(tx[ix])
            ratio=ty[ix]/(anchor[ix]*delta.exp())
            loss=2*(ratio-ratio.log()-1).mean()+.25*delta.square().mean()
            require(bool(torch.isfinite(loss)),'Nonfinite hybrid training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward();optimizer.step();steps+=1
            if epoch==1 and steps in (8,16,32,64,128) and steps != per_epoch: evaluate()
        evaluate()
        if steps-best_step>=per_epoch*4: break
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    predicted=neural_predict(net,vx,vg)
    require(metrics(validation['y'],predicted)['rmse']==best_rmse,'Winner checkpoint replay failed')
    return {'width':x.shape[1],'seed':seed,'selected_update':best_step,'epochs_run':epoch},predicted,history


def fit_adjustment(train,validation,g,vg,rain,vrain):
    x,params=adjust_matrix(policy_features(train,g),rain)
    vx,_=adjust_matrix(policy_features(validation,vg),vrain,params)
    beta,convergence=fit_linear(x,train['y']/g)
    linear=vx@beta
    weights=np.arange(21)/20
    history=[]
    for w in weights:
        p=vg*np.exp(w*linear)
        require(np.isfinite(p).all() and (p>0).all(),'Invalid log-linear forecast')
        history.append(dict(weight=w,**metrics(validation['y'],p)))
    best=min(history,key=lambda a:(a['rmse'],a['weight']))
    return dict(transform=params,coef=beta.tolist(),weight=best['weight'],convergence=convergence),vg*np.exp(best['weight']*linear),history


def gamma_predict(model, classical, scale):
    pred=scale*model.predict(classical)
    require(np.isfinite(pred).all() and np.all(pred>0),'Invalid Gamma forecast')
    return pred


def verify_rain_identity(receipt,split,part):
    doc=read_json(receipt)
    require(doc['status']=='PASS','Weather as-of verification incomplete')
    entry=doc['split_files'][split]
    require(entry['sha256']==part['source_digests'][f'claims_{split}.parquet'],
            'Weather hash disagrees with as-of receipt for '+split)


def code_digests():
    names=[HERE/'experiment.py',HERE/'design.json',PROJECT/'section4_followup/linear_control/experiment.py',
           PROJECT/'section4_followup/gamma_residual/experiment.py',PROJECT/'section4_followup/policy_features/experiment.py',
           PROJECT/'section3/benchmark_models.py']
    return {str(p.relative_to(PROJECT)):sha(p) for p in names}


def columns():
    return [family+'_'+arm for arm in ARM_COLUMNS for family in FAMILIES]


def dev_run(args):
    out=args.run
    require(read_json(args.rain_receipt)['status']=='PASS','Weather provenance must pass before model fitting')
    require(not out.exists(),'Use a new development output directory')
    train=load_split('train',args.claims_dir,args.rain_dir,True)
    val=load_split('validation',args.claims_dir,args.rain_dir,True)
    require(not np.intersect1d(train['ids'],val['ids']).size,'Training and validation ID overlap')
    cp=coverage_parameters(train)
    for part in (train,val): replace_coverage(part,cp)
    support=base_support(train)
    for part in (train,val): pin_to_training_support(part,support)
    asof=sha(args.rain_receipt)
    for split,part in [('train',train),('validation',val)]: verify_rain_identity(args.rain_receipt,split,part)
    out.mkdir(parents=True,exist_ok=False)
    info={'created_utc':now(),'code_sha256':code_digests(),'rain_source_receipt_sha256':asof,
          'coverage_transform':cp,'base_common_training_support':support,'input_sha256':{s:p['source_digests'] for s,p in [('train',train),('validation',val)]},
          'denominators':{s:p['denom'] for s,p in [('train',train),('validation',val)]},
          'selected_common_ids_sha256':{},'torch':torch.__version__,'sklearn':sklearn.__version__}
    for s,p in [('train',train),('validation',val)]:
        np.save(out/f'common_{s}_ids.npy',p['ids'],allow_pickle=False)
        info['selected_common_ids_sha256'][s]=sha(out/f'common_{s}_ids.npy')
    save_json(out/'development_inputs.json',info)
    pairs=pd.DataFrame({'id':val['ids'],'observed':val['y']})
    metrics_rows=[];net_history=[];simple_history=[]
    states={}
    for arm,fields in ARM_COLUMNS.items():
        pars=rain_parameters(train,fields)
        xc,x,rain=inputs(train,pars)
        vxc,vx,vrain=inputs(val,pars)
        scale=float(train['y'].mean())
        estimator=GammaRegressor(alpha=1.,fit_intercept=True,solver='newton-cholesky',max_iter=2000,tol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            estimator.fit(xc,train['y']/scale)
        joblib.dump(estimator,out/(arm+'_gamma.joblib'))
        ga=gamma_predict(estimator,xc,scale)
        gv=gamma_predict(estimator,vxc,scale)
        nninfo,nv,hist=fit_hybrid(train,val,x,vx,ga,gv,out/(arm+'_hybrid.pt'),arm)
        net_history.extend(hist)
        adj,adv,grid=fit_adjustment(train,val,ga,gv,rain,vrain)
        simple_history.extend(dict(arm=arm,**row) for row in grid)
        states[arm]=dict(rain=pars,target_scale=scale,gamma_iterations=int(estimator.n_iter_),hybrid=nninfo,adjustment=adj)
        for name,pred in zip(FAMILIES,[gv,nv,adv]):
            col=name+'_'+arm
            pairs[col]=pred
            metrics_rows.append(dict(arm=arm,model=name,**scores(val['y'],pred)))
        print(arm,'complete',flush=True)
    pairs.to_parquet(out/'validation_predictions.parquet',index=False)
    pd.DataFrame(metrics_rows).to_csv(out/'validation_metrics.csv',index=False)
    pd.DataFrame(net_history).to_csv(out/'hybrid_history.csv',index=False)
    pd.DataFrame(simple_history).to_csv(out/'adjustment_grid.csv',index=False)
    save_json(out/'parameters.json',states)
    thresholds=np.quantile(train['y'],[.9,.99],method='linear')
    files=list(out.glob('*.pt'))+list(out.glob('*.joblib'))+[out/name for name in ['parameters.json','common_train_ids.npy','common_validation_ids.npy','development_inputs.json','validation_predictions.parquet','validation_metrics.csv','hybrid_history.csv','adjustment_grid.csv']]
    require(info['code_sha256']==code_digests(),'Training code changed during fit')
    freeze={'frozen_utc':now(),'fit':'train','selection':'validation','fresh_outcomes_accessed':False,
            'scoring_columns':columns(),'common_training_thresholds_2025usd':{'p90':thresholds[0],'p99':thresholds[1]},
            'source_code_sha256':code_digests(),'model_and_development_files_sha256':{p.name:sha(p) for p in files},
            'rain_source_receipt_sha256':asof}
    save_json(out/'model_freeze.json',freeze)
    print('Model freeze',sha(out/'model_freeze.json'),flush=True)


def forecast(part,run):
    development=read_json(run/'development_inputs.json')
    replace_coverage(part,development['coverage_transform'])
    pin_to_training_support(part,development['base_common_training_support'])
    state=read_json(run/'parameters.json')
    pairs=pd.DataFrame({'id':part['ids']})
    for arm in ARM_COLUMNS:
        s=state[arm]
        xc,x,rain=inputs(part,s['rain'])
        g=gamma_predict(joblib.load(run/(arm+'_gamma.joblib')),xc,s['target_scale'])
        net=Hybrid(s['hybrid']['width'])
        net.load_state_dict(torch.load(run/(arm+'_hybrid.pt'),map_location='cpu',weights_only=True))
        nn_pred=neural_predict(net,x,g)
        ap=s['adjustment']
        ax,_=adjust_matrix(policy_features(part,g),rain,ap['transform'])
        linear=ax@np.asarray(ap['coef'])
        for name,pred in zip(FAMILIES,[g,nn_pred,g*np.exp(ap['weight']*linear)]):
            require(np.isfinite(pred).all() and (pred>0).all(),'Invalid forecast from '+name)
            pairs[name+'_'+arm]=pred
    return pairs


def verified_freeze(args):
    path=args.run/'model_freeze.json'
    info=read_json(path)
    require(info['source_code_sha256']==code_digests(),'Model source changed since freeze')
    require(info['rain_source_receipt_sha256']==sha(args.rain_receipt),'Rainfall provenance changed')
    for name, digest in info['model_and_development_files_sha256'].items():
        require(sha(args.run/name)==digest,'Frozen file changed: '+name)
    return sha(path)


def replay_run(args):
    freeze_hash=verified_freeze(args)
    val=load_split('validation',args.claims_dir,args.rain_dir)
    verify_rain_identity(args.rain_receipt,'validation',val)
    ref=pd.read_parquet(args.run/'validation_predictions.parquet')
    rep=forecast(val,args.run)
    np.testing.assert_array_equal(rep.id,ref.id)
    delta={}
    for col in columns():
        delta[col]=float(np.max(np.abs(rep[col]-ref[col])))
        np.testing.assert_allclose(rep[col],ref[col],rtol=1.e-11,atol=1.e-7)
    dest=args.run/'validation_replay.json'
    payload={'model_freeze_sha256':freeze_hash,'max_abs_difference':delta,'rows':len(ref),'created_utc':now()}
    if dest.exists():
        old=read_json(dest)
        require(old['model_freeze_sha256']==freeze_hash and old['max_abs_difference']==delta,'Different replay exists')
    else:save_json(dest,payload)
    print('Validation replay passed',flush=True)


def predict_fresh(args):
    freeze_hash=verified_freeze(args)
    replay=args.run/'validation_replay.json'
    require(read_json(replay)['model_freeze_sha256']==freeze_hash,'Fresh inference requires validation replay')
    part=load_split('fresh',args.claims_dir,args.rain_dir)
    verify_rain_identity(args.rain_receipt,'fresh',part)
    for split in ['train','validation']:
        prior=np.load(args.run/f'common_{split}_ids.npy',allow_pickle=False)
        require(not np.intersect1d(part['ids'],prior).size,'Fresh cohort overlaps '+split)
    destination=args.run/'fresh'
    require(not destination.exists(),'A fresh forecast has already been published for this run')
    with tempfile.TemporaryDirectory(dir=args.run) as tmp:
        stage=Path(tmp)/'fresh'
        stage.mkdir()
        frame=forecast(part,args.run)
        dest=stage/'predictions.parquet'
        frame.to_parquet(dest,index=False)
        require(pd.read_parquet(dest).equals(frame),'Fresh forecast parquet replay differs')
        save_json(stage/'prediction_receipt.json',dict(model_freeze_sha256=freeze_hash,validation_replay_sha256=sha(replay),
                  fresh_inputs_sha256=part['source_digests'],predictions_sha256=sha(dest),columns=frame.columns.tolist(),
                  denominators=part['denom'],created_utc=now(),feature_only=True))
        stage.rename(destination)
    print('Fresh feature-only predictions published',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','replay','predict-fresh'])
    parser.add_argument('--claims-dir',type=Path,default=STUDY/'claims/prepared')
    parser.add_argument('--rain-dir',type=Path,default=STUDY/'rain')
    parser.add_argument('--rain-receipt',type=Path,required=True)
    parser.add_argument('--run',type=Path,default=HERE/'run_01')
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        {'fit':dev_run,'replay':replay_run,'predict-fresh':predict_fresh}[args.action](args)
