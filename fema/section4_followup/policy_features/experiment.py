"""A matched validation-only comparison of policy exposure inputs for an NFIP severity network."""
import argparse
import json
import math
import os
from pathlib import Path

for variable in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
import pandas as pd
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
RELEASE=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed'
BENCH=PROJECT/'section3/runs/benchmark_01/predictions'
CONDO_CODES=['N','U','A','H','L']


def data(split):
    if split not in ('train','validation'):
        raise ValueError(split)
    fields=['id','loss_year','coverage_2025','policyCount','condominiumCoverageTypeCode']
    rows=pd.read_parquet(RELEASE/'cohort.parquet',columns=fields,filters=[('split','=',split)])
    ids=np.load(RELEASE/f'id_{split}.npy')
    y=np.load(RELEASE/f'y_{split}.npy')
    assert rows.id.is_unique and len(rows)==len(ids) and set(rows.id)==set(ids)
    rows=rows.set_index('id').loc[ids]
    forecasts=pd.read_parquet(BENCH/f'{split}.parquet',columns=['id','prediction','observed'],filters=[('family','=','B3')])
    assert forecasts.id.is_unique and set(forecasts.id)==set(ids)
    forecasts=forecasts.set_index('id').loc[ids]
    np.testing.assert_array_equal(forecasts.observed,y)
    gamma=forecasts.prediction.to_numpy()
    assert np.isfinite(gamma).all() and np.all(gamma>0)
    coverage=pd.to_numeric(rows.coverage_2025,errors='raise').to_numpy(float)
    # Section 1 requires nonnegative coverage at the representation stage, with training imputation.
    coverage=np.where(coverage>=0,np.log1p(np.maximum(0,coverage)),np.nan)
    count=pd.to_numeric(rows.policyCount,errors='coerce').to_numpy(float)
    valid=np.isfinite(count) & (count>=1)
    log_count=np.log(np.maximum(1,np.where(valid,count,1)))
    code=rows.condominiumCoverageTypeCode.astype('string').fillna('').str.strip().str.upper()
    columns=[np.log(gamma),coverage,log_count,(~valid).astype(float)]
    columns.extend(code.eq(k).to_numpy(dtype=float) for k in CONDO_CODES[1:])
    columns.append((~code.isin(CONDO_CODES)).to_numpy(dtype=float))
    return np.column_stack(columns),gamma,y,ids,dict(n=len(y),multi_unit_n=int((valid & (count>1)).sum()),
            unavailable_count_n=int((~valid).sum()),condo_counts={str(k):int(v) for k,v in code.value_counts().items()})


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    x,g,y,_,train_info=data('train')
    xv,gv,yv,ids,val_info=data('validation')
    med=np.nanmedian(x[:,:3],axis=0)
    for a in (x,xv):
        a[:,:3]=np.where(np.isfinite(a[:,:3]),a[:,:3],med)
    center=x[:,:3].mean(axis=0)
    scale=x[:,:3].std(axis=0)
    assert np.all(scale>0)
    for a in (x,xv):
        a[:,:3]=(a[:,:3]-center)/scale
        assert np.isfinite(a).all()
    (out/'preprocessing.json').write_text(json.dumps(dict(medians=med.tolist(),centers=center.tolist(),scales=scale.tolist(),
            features=['log_gamma','log1p_coverage','log_policy_count','unavailable_policy_count',*['condo_'+c for c in CONDO_CODES[1:]],'condo_unknown'],
            train=train_info,validation=val_info),indent=2)+'\n')
    ratio=torch.from_numpy((y/g).astype(np.float32))
    log_ratio=torch.log(ratio)
    hist=[]; scores=[]
    pairs=pd.DataFrame(dict(id=ids))
    def predict(net,inputs):
        with torch.inference_mode():
            corr=math.log(4)*torch.tanh(net(inputs)[:,0])
            return gv*np.exp(corr.numpy().astype(np.float64))
    for arm in ('control','policy'):
        tx=x.copy();vx=xv.copy()
        if arm=='control':
            tx[:,2:]=0.;vx[:,2:]=0.
        tx=torch.from_numpy(tx.astype(np.float32));vx=torch.from_numpy(vx.astype(np.float32))
        for seed in (42,43,44):
            torch.manual_seed(seed)
            net=nn.Sequential(nn.Linear(tx.shape[1],6),nn.Tanh(),nn.Linear(6,1))
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
            opt=torch.optim.Adam(net.parameters(),lr=.01)
            best=math.inf
            checkpoint=out/f'{arm}_{seed}.pt'
            for step in range(121):
                if step%5==0:
                    pred=predict(net,vx)
                    rmse=float(np.sqrt(np.mean((pred-yv)**2)))
                    if step==0: np.testing.assert_array_equal(pred,gv)
                    hist.append(dict(arm=arm,seed=seed,update=step,rmse=rmse))
                    if rmse<best:
                        best=rmse;best_step=step;torch.save(net.state_dict(),checkpoint)
                if step==120: break
                opt.zero_grad()
                corr=math.log(4)*torch.tanh(net(tx)[:,0])
                loss=(ratio*torch.exp(-corr)-log_ratio+corr-1).mean()+.02*corr.square().mean()
                if not torch.isfinite(loss): raise ValueError('Nonfinite objective')
                loss.backward();opt.step()
            net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
            pred=predict(net,vx)
            assert float(np.sqrt(np.mean((pred-yv)**2)))==best
            pairs[f'{arm}_{seed}']=pred
            scores.append(dict(arm=arm,seed=seed,best_update=best_step,rmse=best,
                               mae=np.abs(yv-pred).mean(),aggregate_ratio=pred.sum()/yv.sum()))
            print(scores[-1],flush=True)
    pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'metrics.csv',index=False)
    pairs.to_parquet(out/'validation_paired.parquet',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'run_01',help='New output directory')
    main(parser.parse_args().out.resolve())
