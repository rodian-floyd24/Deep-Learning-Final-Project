"""Replay the saved validation group and bin tables from released IDs and saved predictions."""
import json
import numpy as np
import pandas as pd


def verify_tables(root,out):
    result=out/'results'
    tr=pd.read_parquet(out/'predictions/train.parquet',columns=['family','observed','prediction'])
    val=pd.read_parquet(out/'predictions/validation.parquet')
    ytrain=np.load(root/'data/processed/y_train.npy',allow_pickle=False)
    cut=np.quantile(ytrain,[.90,.99],method='linear')
    saved_cut=json.loads((result/'tail_thresholds.json').read_text())
    np.testing.assert_equal(cut,[saved_cut['p90'],saved_cut['p99']])
    meta=pd.read_parquet(root/'data/processed/cohort.parquet',columns=['id','loss_year','countyCode','occupancy_group'],
                         filters=[('split','=','validation')])
    groups=pd.read_csv(result/'validation_subgroups.csv',dtype={'group_value':'string'},keep_default_na=False)
    tails=pd.read_csv(result/'tail_diagnostics.csv',float_precision='round_trip')
    bins=pd.read_csv(result/'calibration_bins.csv',float_precision='round_trip')
    validations=0
    for family, block in val.groupby('family'):
        if not np.array_equal(block.id,meta.id):
            raise AssertionError('Validation metadata does not align with predictions')
        y=block.observed.to_numpy(); pred=block.prediction.to_numpy(); err=pred-y; sse=float(err@err)
        def check_errors(mask, row):
            n=int(np.count_nonzero(mask))
            assert n==row.n and row.sparse==(n<30)
            if n:
                e=err[mask]; obs=y[mask]
                want=[np.sqrt(np.dot(e,e)/n),np.abs(e).mean(),e.mean(),pred[mask].sum()/obs.sum(),np.dot(e,e)/sse]
                got=[row.rmse,row.mae,row.bias,row.aggregate_ratio,row.sse_share]
                np.testing.assert_allclose(got,want,rtol=1e-10,atol=1e-7)
        for field, records in groups[groups.family==family].groupby('group_field'):
            labels=meta[field].astype('string').str.strip().replace('',pd.NA).fillna('<missing>')
            if set(labels)!=set(records.group_value): raise AssertionError(f'Group mismatch: {field}')
            for row in records.itertuples():
                check_errors(labels.eq(row.group_value).to_numpy(bool),row); validations+=1
        masks={'below_p90':y<cut[0], 'at_or_above_p90':y>=cut[0],
               'p90_to_p99':(y>=cut[0])&(y<cut[1]), 'at_or_above_p99':y>=cut[1]}
        for row in tails[tails.family==family].itertuples():
            check_errors(masks[row.band],row);validations+=1
        train=tr.loc[tr.family==family,'prediction'].to_numpy()
        edges=np.quantile(train,np.arange(1,10)/10,method='inverted_cdf')
        edges=np.r_[-np.inf,np.unique(edges[edges>train.min()]),np.inf]
        table=bins[bins.family==family].sort_values('bin')
        np.testing.assert_array_equal(table.lower_inclusive,edges[:-1])
        np.testing.assert_array_equal(table.upper_exclusive,edges[1:])
        for row in table.itertuples():
            m=(pred>=row.lower_inclusive)&(pred<row.upper_exclusive)
            t=(train>=row.lower_inclusive)&(train<row.upper_exclusive)
            assert m.sum()==row.n and t.sum()==row.train_n
            if m.any():
                np.testing.assert_allclose([row.observed_mean,row.predicted_mean,row.bias],
                                          [y[m].mean(),pred[m].mean(),err[m].mean()],rtol=1e-10,atol=1e-7)
            validations+=1
    return {'status':'PASS','group_tail_and_calibration_rows_independently_checked':validations,
            'families_checked':int(val.family.nunique()),'training_p90':float(cut[0]),'training_p99':float(cut[1])}
