"""Assemble a complete-case storm experiment without opening held-out payments."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'inputs'
TOKEN=re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?")
LENGTH=256


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def save_npz(path,arrays):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def flag(s):
    assert s.notna().all()
    v=s.astype(str).str.lower()
    assert v.isin(['1','0','true','false']).all()
    return v.isin(['1','true'])


def pooled(arr):
    assert arr.shape==(2,128,128)
    assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1
    assert np.isin(arr[1],[0,1]).all() and np.all(arr[0][arr[1]==0]==0)
    return arr.reshape(2,64,2,64,2).max(axis=(2,4))


def run():
    OUT.mkdir(exist_ok=True)
    ck=HERE/'context_keys.csv'
    wr=HERE/'weather/receipt.json'
    wc=HERE/'weather/contexts.csv'
    rt=HERE/'weather/tensors.npz'
    roster=HERE/'claims/roster.parquet'
    cf=HERE/'claims/test_forecasts.parquet'
    cd=HERE/'claims/development.parquet'
    weather_receipt=json.loads(wr.read_text())
    for f,k in ((ck,'context_keys_sha256'),(wc,'table_sha256'),(rt,'tensors_sha256')):
        assert sha(f)==weather_receipt[k], k
    baseline_receipt=HERE/'claims/baseline_receipt.json'
    baseline_hashes=json.loads(baseline_receipt.read_text())
    assert baseline_hashes['roster_sha256']==sha(roster)
    for f in (cf,cd):
        assert sha(f)==baseline_hashes['files'][f.name]
    keys=pd.read_csv(ck,dtype={'county_fips':str})
    weather=pd.read_csv(wc,dtype={'county_fips':str})
    claims=pd.read_parquet(roster)
    assert keys.context_id.is_unique and weather.context_id.is_unique and set(keys.context_id)==set(weather.context_id)
    assert claims.id.is_unique and claims.groupby('storm_id').split.nunique().max()==1
    for split,end in [('train','2019-01-01'),('validation','2021-01-01')]:
        assert pd.to_datetime(claims.loc[claims.split==split,'open_date'],utc=True).lt(pd.Timestamp(end,tz='UTC')).all()
    weather['matched']=flag(weather.matched)
    assert np.array_equal(weather.matched,flag(weather.radar_available)&flag(weather.text_available))
    small=weather[['context_id','split','weather_day','office','status','text_reason','radar_reason','matched',
                   'document_id','text_path','source_path','text_sha256','raw_sha256','chip_sha256','radar_path',
                   'issue_utc','text_available_by_utc','radar_available_by_proxy_utc','anchor_utc','intake_cutoff_utc']]
    mapping=claims.merge(small,on=['context_id','split'],how='left',validate='many_to_one',suffixes=('','_weather'))
    mapped=mapping['matched'].eq(True)
    mapping['eligible']=mapped
    for k in ('status','text_reason','radar_reason'):
        mapping[k]=mapping[k].fillna('no_geographic_context')
    coverage=mapping.groupby(['split','storm_id','storm_name'],as_index=False).agg(
            candidate_claims=('id','size'),retained=('eligible','sum'),candidate_contexts=('context_id','nunique'),
            first_loss=('loss_date','min'),last_loss=('loss_date','max'))
    coverage['retained_fraction']=coverage.retained/coverage.candidate_claims
    coverage.to_csv(OUT/'coverage.csv',index=False)
    mapping.groupby(['split','storm_id','status','text_reason','radar_reason'],dropna=False).size().rename('claims').reset_index().to_csv(OUT/'eligibility.csv',index=False)
    m=mapping[mapped].copy()
    assert len(m) and set(m.split)=={'train','validation','test'}
    actual_cut=pd.to_datetime(m.open_date,utc=True)
    earliest=pd.to_datetime(m.intake_cutoff_utc_weather if 'intake_cutoff_utc_weather' in m else m.intake_cutoff_utc,utc=True)
    assert earliest.le(actual_cut).all()
    for col in ('text_available_by_utc','radar_available_by_proxy_utc'):
        assert pd.to_datetime(m[col],utc=True,format='mixed').lt(earliest).all()
    cc=weather[weather.matched].sort_values(['weather_day','county_fips']).copy()
    cc=cc[cc.context_id.isin(set(m.context_id))].reset_index(drop=True)
    for key, group in cc.groupby('split'):
        assert len(group)
    for col in ('context_id','document_id','text_sha256','weather_day'):
        assert cc.groupby(col).split.nunique().max()==1, f'{col} shared across partitions'
    assert pd.to_datetime(cc.issue_utc,utc=True,format='mixed').le(pd.to_datetime(cc.anchor_utc,utc=True,format='mixed')).all()
    docs={}
    for r in cc.drop_duplicates('document_id').itertuples():
        file=HERE/r.text_path
        assert sha(file)==r.text_sha256 and sha(HERE/r.source_path)==r.raw_sha256
        docs[r.document_id]=TOKEN.findall(file.read_text().casefold())
        assert docs[r.document_id]
    train_docs=set(cc.loc[cc.split=='train','document_id'])
    freq=Counter(term for doc in train_docs for term in docs[doc])
    vocab={'<PAD>':0,'<UNK>':1}
    vocab.update({term:i+2 for i,term in enumerate(sorted(freq,key=lambda t:(-freq[t],t))[:4094])})
    save_json(OUT/'vocabulary.json',vocab)
    toks=np.zeros((len(cc),LENGTH),dtype=np.int64)
    for i,d in enumerate(cc.document_id):
        words=[vocab.get(w,1) for w in docs[d][:LENGTH]]
        toks[i,:len(words)]=words
    with np.load(rt,allow_pickle=False) as source:
        indices=pd.Index(source['context_id'].astype(str)).get_indexer(cc.context_id)
        assert (indices>=0).all() and pd.Index(indices).is_unique
        native=source['radar']
        reduced=np.empty((len(cc),2,64,64),dtype=np.float32)
        for i,j in enumerate(indices):
            reduced[i]=pooled(native[j])
        del native
    dev=pd.read_parquet(cd)
    test=pd.read_parquet(cf)
    assert dev.id.is_unique and test.id.is_unique and set(dev.id).isdisjoint(test.id)
    assert not set(test.columns).intersection({'observed','y','amountPaidOnBuildingClaim'})
    for which,select,src in [('development',m.split!='test',dev),('test_features',m.split=='test',test)]:
        rr=m[select].sort_values(['split','storm_id','id']).copy()
        sub=cc[cc.context_id.isin(set(rr.context_id))]
        off=sub.index.to_numpy()
        ci=pd.Index(sub.context_id).get_indexer(rr.context_id)
        assert (ci>=0).all()
        row=src.set_index('id').loc[rr.id]
        baseline=row.baseline.to_numpy(dtype=float)
        assert np.isfinite(baseline).all() and (baseline>0).all()
        arrays=dict(id=rr.id.to_numpy(dtype=np.int64),storm=rr.storm_id.to_numpy(dtype=str),split=rr.split.to_numpy(dtype=str),
                    baseline=baseline,context_index=ci,context_ids=sub.context_id.to_numpy(dtype=str),
                    radar=reduced[off],tokens=toks[off],attention_mask=toks[off]!=0)
        if which=='development':
            arrays['y']=row.y.to_numpy(dtype=float)
            assert np.isfinite(arrays['y']).all() and (arrays['y']>0).all()
        save_npz(OUT/(which+'.npz'),arrays)
    summary={}
    for split in ('train','validation','test'):
        s=m[m.split==split];c=cc[cc.split==split]
        summary[split]=dict(candidate=int((claims.split==split).sum()),claims=len(s),storms=s.storm_id.nunique(),
                            contexts=len(c),discussions=c.document_id.nunique(),dates=c.weather_day.nunique(),offices=c.office.nunique())
    hashes={str(p.relative_to(HERE)):sha(p) for p in (wr,wc,rt,ck,roster,cf,cd,baseline_receipt,HERE/'protocol.json',
            OUT/'development.npz',OUT/'test_features.npz',OUT/'vocabulary.json',OUT/'eligibility.csv',OUT/'coverage.csv',Path(__file__))}
    save_json(OUT/'receipt.json',dict(status='PASS',splits=summary,sha256=hashes,vocabulary_size=len(vocab),
             radar_shape=list(reduced.shape),sequence_length=LENGTH,test_outcomes_opened=False))
    print(json.dumps(summary))


if __name__=='__main__':run()
