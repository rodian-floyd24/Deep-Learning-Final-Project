"""Compare saved validation predictions on identical IDs. Writes descriptive diagnostics only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
RELEASE=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed'
ORIGINAL=PROJECT/'section4/runs/neural_01'
STAND=HERE/'standalone/run_01'
HYBRID=HERE/'gamma_residual/run_01'
POLICY=HERE/'policy_features/run_01'
LINEAR=HERE/'linear_control/run_01'


def read_json(p):
    return json.loads(p.read_text())


def aligned(source,ids):
    frame=pd.read_parquet(source)
    if not frame.id.is_unique or len(frame)!=len(ids) or set(frame.id)!=set(ids):
        raise ValueError(f'Claim identity mismatch in {source}')
    return frame.set_index('id').loc[ids]


def compare():
    ids=np.load(RELEASE/'id_validation.npy')
    y=np.load(RELEASE/'y_validation.npy')
    assert len(y)==len(ids)==7805
    original=aligned(ORIGINAL/'validation_paired.parquet',ids)
    np.testing.assert_array_equal(original.observed,y)
    meta=pd.read_parquet(RELEASE/'cohort.parquet',columns=['id','dateOfLoss','policyCount'],filters=[('split','=','validation')])
    assert meta.id.is_unique and set(meta.id)==set(ids)
    meta=meta.set_index('id').loc[ids]
    year=meta.dateOfLoss.dt.year.to_numpy()
    assert set(year)=={2019,2020}
    month=meta.dateOfLoss.dt.strftime('%Y-%m').to_numpy()
    multi=pd.to_numeric(meta.policyCount).to_numpy()>1
    cuts=read_json(PROJECT/'section3/runs/benchmark_01/results/tail_thresholds.json')
    p90,p99=cuts['p90'],cuts['p99']
    assert np.array_equal(np.quantile(np.load(RELEASE/'y_train.npy'),[.9,.99]),[p90,p99])

    preds={}; design={}; recorded={}
    def add(name,seed,values,rmse,primary):
        key=(name,seed)
        arr=np.asarray(values,dtype=float)
        if key in preds or arr.shape!=y.shape or not np.isfinite(arr).all() or (arr<0).any():
            raise ValueError(f'Invalid prediction vector for {key}')
        preds[key]=arr;design[key]=primary;recorded[key]=float(rmse)

    ref=pd.read_csv(ORIGINAL/'results/validation_comparison.csv').set_index('model')
    add('Original MLP',42,original.MLP,ref.loc['MLP','rmse'],True)
    add('Frozen Gamma',0,original.Gamma,ref.loc['Gamma','rmse'],True)
    raw=aligned(STAND/'validation_predictions.parquet',ids)
    np.testing.assert_array_equal(raw.observed,y)
    label={'M03_quarter':'Original MLP, finer checkpoints','positive_mse':'Positive MLP, MSE','positive_gamma':'Positive MLP, Gamma loss'}
    for row in pd.read_csv(STAND/'fits.csv').itertuples():
        add(label[row.candidate],row.seed,raw[f'{row.candidate}_seed{row.seed}'],row.rmse,row.seed==42)
    label={'gamma_deviance':'Gamma + neural correction, Gamma loss','scaled_dollar_mse':'Gamma + neural correction, MSE'}
    for row in pd.read_csv(HYBRID/'scores.csv').itertuples():
        frame=aligned(HYBRID/f'{row.objective}_seed{row.seed}_validation.parquet',ids)
        add(label[row.objective],row.seed,frame.prediction,row.rmse,row.seed==42)
    exposure=aligned(POLICY/'validation_paired.parquet',ids)
    labels={'control':'Small neural correction, coverage inputs','policy':'Small neural correction, coverage + policy inputs'}
    for row in pd.read_csv(POLICY/'metrics.csv').itertuples():
        add(labels[row.arm],row.seed,exposure[f'{row.arm}_{row.seed}'],row.rmse,row.seed==42)
    linear=aligned(LINEAR/'validation_paired.parquet',ids)
    lin_metrics=pd.read_csv(LINEAR/'metrics.csv').set_index('arm')
    for arm in ('control','policy'):
        add('Log-linear correction, '+('coverage inputs' if arm=='control' else 'coverage + policy inputs'),
            0,linear[arm],lin_metrics.at[arm,'rmse'],True)
    shrink=aligned(LINEAR/'validation_shrinkage.parquet',ids)
    grid=pd.read_csv(LINEAR/'shrinkage_metrics.csv')
    shrunk_metrics=grid.loc[grid.selected].set_index('arm')
    for arm in ('control','policy'):
        add('Shrunk log-linear correction, '+('coverage inputs' if arm=='control' else 'coverage + policy inputs'),
            0,shrink[arm],shrunk_metrics.at[arm,'rmse'],True)
    gamma=original.Gamma.to_numpy();old=original.MLP.to_numpy()
    scopes={'All claims':np.ones(len(y),dtype=bool),'2019':year==2019,'2020':year==2020,
            'Multiple insured units':multi,'Other unit counts':~multi,'Below P90':y<p90,
            'P90 to below P99':(y>=p90)&(y<p99),'P99 and above':y>=p99}
    results=[];stress=[]
    for (name,seed),pred in preds.items():
        err=pred-y; sq=err**2; gamma_sq=(gamma-y)**2;old_sq=(old-y)**2
        for scope,mask in scopes.items():
            rmse=np.sqrt(sq[mask].mean())
            if scope=='All claims':
                np.testing.assert_allclose(rmse,recorded[name,seed],rtol=1e-12,atol=1e-7)
            results.append(dict(model=name,seed=seed,primary=design[name,seed],group=scope,n=int(mask.sum()),
                rmse=rmse,mae=np.abs(err[mask]).mean(),ratio=pred[mask].sum()/y[mask].sum(),
                bias=err[mask].mean(),under_n=int((err[mask]<0).sum()),sse_share=sq[mask].sum()/sq.sum(),
                rmse_gain_vs_gamma=np.sqrt(gamma_sq[mask].mean())-rmse,
                rmse_gain_vs_original_mlp=np.sqrt(old_sq[mask].mean())-rmse,
                gamma_minus_model_sse=(gamma_sq[mask]-sq[mask]).sum()))
        for m in sorted(set(month)):
            keep=month!=m
            stress.append(dict(model=name,seed=seed,omitted_month=m,omitted_n=int((~keep).sum()),
                gamma_minus_model_sse_omitted=(gamma_sq[~keep]-sq[~keep]).sum(),
                remaining_rmse_gain_vs_gamma=np.sqrt(gamma_sq[keep].mean())-np.sqrt(sq[keep].mean())))
    out=HERE/'results';out.mkdir(exist_ok=True)
    scores=pd.DataFrame(results)
    scores.to_csv(out/'validation_diagnostics.csv',index=False)
    pd.DataFrame(stress).to_csv(out/'month_sensitivity.csv',index=False)
    scores.loc[scores.primary & (scores.group=='All claims')].sort_values('rmse').to_csv(out/'primary_validation_scores.csv',index=False)
    return scores


if __name__=='__main__':
    compare()
