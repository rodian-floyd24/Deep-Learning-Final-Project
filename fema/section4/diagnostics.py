"""Compute paired post-freeze diagnostics using the saved comparison, without refitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from section3.benchmark_models import scores
from section3.benchmark_diagnostics import calibration_edges

MODELS = ('OLS', 'Gamma', 'MLP')
PERIODS = ('validation', 'test')
BANDS = ('Below P90', 'P90 to below P99', 'P99 and above')
COUNTS = {'validation': 7805, 'test': 46414}
METRICS = ('rmse','mae','r2','bias','aggregate_ratio','observed_total','predicted_total')


def read_json(path):
    return Path(path).read_text(encoding='utf-8')


def get_json(path):
    return json.loads(read_json(path))


def checked_vectors(frame, split):
    if len(frame) != COUNTS[split] or not frame.split.eq(split).all() or not frame.id.is_unique or frame.id.isna().any():
        raise ValueError('Incomplete or duplicated comparison rows in '+split)
    y=frame.observed.to_numpy(dtype=np.float64)
    if not (np.isfinite(y).all() and (y>0).all()):
        raise ValueError('Invalid dollar observations')
    for model in MODELS:
        raw=frame[model+'_raw'].to_numpy(dtype=np.float64)
        pred=frame[model].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all() or not np.array_equal(pred,np.maximum(raw,0.0)):
            raise ValueError('Invalid score projection for '+model)


def frozen_edges(out, benchmark, freeze):
    old=pd.read_csv(benchmark/'results/calibration_bins.csv',float_precision='round_trip')
    edges={}
    for model in MODELS:
        if model=='MLP':
            train=pd.read_parquet(out/'predictions/train.parquet',columns=['prediction'])
            want=calibration_edges(train.prediction.to_numpy())
        else:
            name={'Gamma':'B3','OLS':'B1'}[model]
            cut=old[old.family==name].sort_values('bin')
            np.testing.assert_array_equal(cut.lower_inclusive.iloc[1:],cut.upper_exclusive.iloc[:-1])
            want=np.r_[cut.lower_inclusive.iloc[0],cut.upper_exclusive.to_numpy()]
        saved=freeze['calibration_edges'][model]
        upper=[float('inf') if row['upper_exclusive'] is None else row['upper_exclusive'] for row in saved]
        lower=[-float('inf') if row['lower_inclusive'] is None else row['lower_inclusive'] for row in saved]
        edges[model]=np.r_[lower[0],upper]
        np.testing.assert_array_equal(lower[1:],upper[:-1])
        np.testing.assert_array_equal(edges[model],want)
    return edges


def summarize_period(frame,split,cuts,edges):
    checked_vectors(frame,split)
    y=frame.observed.to_numpy(dtype=np.float64)
    band=np.searchsorted(cuts,y,side='right')
    summaries=[]; bands=[]; groups=[]; paired=[]; bins=[]
    for model in MODELS:
        pred=frame[model].to_numpy(dtype=np.float64)
        error=pred-y
        sq=np.square(error)
        overall=scores(y,pred)
        raw=frame[model+'_raw'].to_numpy(dtype=np.float64)
        summaries.append({'split':split,'model':model,**overall,'negative_raw_n':int((raw<0).sum()),
                          'negative_raw_fraction':float((raw<0).mean()),'raw_minimum':float(raw.min())})
        part=[]
        for i,label in enumerate(BANDS):
            m=band==i
            metrics=scores(y[m],pred[m])
            sums=float(sq[m].sum())
            part.append({'split':split,'model':model,'band':label,**metrics,'signed_total_error':float(error[m].sum()),
                         'sse':sums,'sse_share':sums/float(sq.sum()) if sq.sum() else np.nan,
                         'underpredicted_n':int((error[m]<0).sum()),'underpredicted_fraction':float((error[m]<0).mean()) if m.any() else np.nan,
                         'sparse':int(m.sum())<30})
        assert sum(r['n'] for r in part)==len(y)
        for col,want in [('signed_total_error',pred.sum()-y.sum()),('sse',sq.sum()),('observed_total',y.sum()),('predicted_total',pred.sum())]:
            np.testing.assert_allclose(sum(r[col] for r in part),want,rtol=1e-11,atol=1e-5)
        bands.extend(part)
        for field in ('loss_year','occupancy_group'):
            levels=frame[field].astype('string').fillna('Missing').replace('','Missing').to_numpy(dtype=str)
            count=0
            for level in sorted(set(levels)):
                m=levels==level
                count+=int(m.sum())
                groups.append({'split':split,'field':field,'group':level,'model':model,**scores(y[m],pred[m]),'sparse':int(m.sum())<30})
            assert count==len(y)
        bin_id=np.searchsorted(edges[model][1:-1],pred,side='right')
        count=0
        for i,(lo,hi) in enumerate(zip(edges[model][:-1],edges[model][1:])):
            m=bin_id==i
            count+=int(m.sum())
            bins.append({'split':split,'model':model,'bin':i+1,'lower_inclusive':lo,'upper_exclusive':hi,'n':int(m.sum()),
                         'observed_mean':float(y[m].mean()) if m.any() else None,'predicted_mean':float(pred[m].mean()) if m.any() else None,'sparse':int(m.sum())<30})
        assert count==len(y)
    deltas=np.square(y-frame.Gamma.to_numpy())-np.square(y-frame.MLP.to_numpy())
    for i,label in enumerate(BANDS):
        m=band==i
        paired.append({'split':split,'band':label,'n':int(m.sum()),'gamma_minus_mlp_sse':float(deltas[m].sum()),
                       'contribution_to_mse_change':float(deltas[m].sum()/len(y))})
    independent=np.square(y-frame.Gamma).sum()-np.square(y-frame.MLP).sum()
    np.testing.assert_allclose(sum(r['gamma_minus_mlp_sse'] for r in paired),independent,rtol=1e-10,atol=.05)
    return summaries,bands,paired,groups,bins


def collect(out,benchmark):
    d=out/'results';d.mkdir(exist_ok=True)
    freeze=get_json(out/'neural_freeze.json')
    thresholds=get_json(benchmark/'results/tail_thresholds.json')
    cuts=[thresholds['p90'],thresholds['p99']]
    np.testing.assert_array_equal([freeze['tail_thresholds'][k] for k in ('p90','p99')],cuts)
    edges=frozen_edges(out,benchmark,freeze)
    blocks=[[] for _ in range(5)]
    ids={}
    for split,path in zip(PERIODS,[out/'validation_paired.parquet',out/'final/paired_test.parquet']):
        frame=pd.read_parquet(path)
        ids[split]=frame.id
        for store,new in zip(blocks,summarize_period(frame,split,cuts,edges),strict=True):
            store.extend(new)
    assert not np.intersect1d(ids['validation'],ids['test']).size
    summary,band,paired,sub,cal=map(pd.DataFrame,blocks)
    final=pd.read_csv(out/'final/final_scores.csv',float_precision='round_trip').set_index('model')
    development=pd.read_csv(benchmark/'results/family_comparison.csv',float_precision='round_trip').set_index('family')
    details=get_json(out/'selected.json')
    for key in METRICS:
        for model in MODELS:
            actual=summary.loc[summary.model.eq(model)].set_index('split')[key]
            np.testing.assert_allclose(actual['test'],final.at[model,key],rtol=1e-11,atol=1e-5)
            if model=='MLP':
                if key not in details['validation_metrics']: continue
                expected=details['validation_metrics'][key]
            else:
                expected=development.loc[{'Gamma':'B3','OLS':'B1'}[model], 'validation_'+key]
            np.testing.assert_allclose(actual['validation'],expected,rtol=1e-10,atol=1e-5)
    for split in PERIODS:
        s=summary[summary.split==split].copy().set_index('model')
        for b in ['OLS','Gamma']:
            diff=s.at[b,'rmse']-s.at['MLP','rmse']
            s['mlp_improvement_vs_'+b.lower()+'_usd']=np.nan
            s['mlp_improvement_vs_'+b.lower()+'_pct']=np.nan
            s.loc['MLP','mlp_improvement_vs_'+b.lower()+'_usd']=diff
            s.loc['MLP','mlp_improvement_vs_'+b.lower()+'_pct']=100*diff/s.at[b,'rmse']
        s.reset_index().to_csv(d/(split+'_comparison.csv'),index=False)
    for name,tab in [('band_diagnostics',band),('paired_band_contributions',paired),('subgroups',sub),('calibration',cal)]:
        tab.to_csv(d/(name+'.csv'),index=False)
    allfits=pd.read_csv(benchmark/'results/candidate_results.csv')
    cost=final.loc[list(MODELS),['parameter_count','training_seconds','prediction_seconds']].copy()
    cost['family_search_seconds']=[float(allfits.loc[allfits.family.eq(k),'fit_seconds'].sum()) for k in ('B1','B3')]+[details['search_seconds']]
    cost['extra_seed_check_seconds']=[0.,0.,details['sensitivity_seconds']]
    cost.to_csv(d/'complexity.csv')
    return summary,band,paired,sub,cal,cost
