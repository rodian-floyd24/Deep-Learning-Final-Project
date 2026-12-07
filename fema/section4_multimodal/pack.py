"""Verify temporal alignment and publish a portable, label-aligned multimodal pilot."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
MAX_LEN=256
TOKEN=re.compile(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    keys=pd.read_csv(HERE/'context_keys.csv',dtype={'county_fips':str})
    claims=pd.read_csv(HERE/'claim_keys.csv')
    br=read(HERE/'baseline_receipt.json')
    ir=read(HERE/'images/receipt.json')
    tr=read(HERE/'text/receipt.json')
    assert sha(HERE/'baseline_inputs.npz')==br['baseline_inputs_sha256']
    assert ir['context_keys_sha256']==tr['context_keys_sha256']==sha(HERE/'context_keys.csv')
    assert ir['index_sha256']==sha(HERE/'images/index.csv') and ir['tensors_sha256']==sha(HERE/'images/tensors.npz')
    assert tr['table_sha256']==sha(HERE/'text/context_text.csv')
    image_index=pd.read_csv(HERE/'images/index.csv')
    texts=pd.read_csv(HERE/'text/context_text.csv')
    assert set(keys.context_id)==set(texts.context_id)==set(image_index.context_id)
    assert not keys.context_id.duplicated().any()
    texts=texts[texts.text_available.eq(1)]
    image_index=image_index[image_index.admitted.eq(True)]
    keep=keys.merge(texts[['context_id','document_id','text_path','source_path','source_url','issue_utc','available_by_utc','text_sha256','words']],
                    on='context_id',how='inner',validate='one_to_one').merge(
        image_index[['context_id','radar_path','available_by_proxy_utc','png_url','wld_url','encoded_fraction','peak_dbz']],
        on='context_id',how='inner',validate='one_to_one')
    assert len(keep) and set(keep.split)=={'train','validation'}
    kept=claims[claims.context_id.isin(keep.context_id)].copy()
    merged=kept.merge(keep[['context_id','split','weather_day','intake_cutoff_utc']],on=['context_id','split'],validate='many_to_one')
    actual_cut=pd.to_datetime(merged.openDate,utc=True)
    assert pd.to_datetime(merged.intake_cutoff_utc,utc=True).le(actual_cut).all()
    expected=pd.to_datetime(merged.dateOfLoss)
    expected=expected.where(expected.lt(pd.to_datetime(merged.openDate)),pd.to_datetime(merged.openDate)-pd.Timedelta(days=1))
    assert expected.eq(pd.to_datetime(merged.weather_day)).all()
    for field in ['available_by_utc','available_by_proxy_utc']:
        assert pd.to_datetime(keep[field],utc=True).lt(pd.to_datetime(keep.intake_cutoff_utc,utc=True)).all()
    assert pd.to_datetime(keep.issue_utc,utc=True).le(pd.to_datetime(keep.anchor_utc,utc=True)).all()
    docs={}
    for row in keep.itertuples():
        path=HERE/row.text_path
        assert sha(path)==row.text_sha256
        docs[row.document_id]=TOKEN.findall(path.read_text().casefold())
        assert len(docs[row.document_id]) and (HERE/row.radar_path).is_file()
    train=keep[keep.split.eq('train')]
    valid=keep[keep.split.eq('validation')]
    for field in ['weather_day','document_id','text_sha256']:
        assert set(train[field]).isdisjoint(valid[field])
    # Each training forecast discussion casts one vote per token occurrence, regardless of how many claims share it.
    freq=Counter(token for doc in set(train.document_id) for token in docs[doc])
    terms=sorted(freq,key=lambda s:(-freq[s],s))[:4094]
    vocabulary={'<PAD>':0,'<UNK>':1,**{word:i+2 for i,word in enumerate(terms)}}
    (HERE/'vocabulary.json').write_text(json.dumps(vocabulary,indent=2)+'\n')
    tokens=np.zeros((len(keep),MAX_LEN),dtype=np.int64)
    for i,doc in enumerate(keep.document_id):
        seq=[vocabulary.get(token,1) for token in docs[doc][:MAX_LEN]]
        tokens[i,:len(seq)]=seq
    assert tokens.max()<len(vocabulary)
    with np.load(HERE/'images/tensors.npz',allow_pickle=False) as z:
        ix=pd.Index(z['context_id']).get_indexer(keep.context_id)
        assert (ix>=0).all()
        radar=z['radar'][ix]
    assert radar.shape==(len(keep),2,128,128) and np.isfinite(radar).all()
    assert np.isin(radar[:,1],[0.,1.]).all() and np.all(radar[:,0][radar[:,1]==0]==0)
    ids=kept.id.to_numpy(dtype=np.int64)
    context_i=pd.Index(keep.context_id).get_indexer(kept.context_id)
    assert (context_i>=0).all() and np.array_equal(keep.context_id.to_numpy()[context_i],kept.context_id)
    with np.load(HERE/'baseline_inputs.npz',allow_pickle=False) as b:
        ix=pd.Index(b['id']).get_indexer(ids)
        assert (ix>=0).all()
        arrays={k:b[k][ix] for k in ('X','baseline','gamma','y')}
    assert arrays['X'].shape==(len(ids),115) and all(np.isfinite(a).all() for a in arrays.values())
    assert np.all(arrays['y']>0)
    pack=HERE/'pilot.npz'
    np.savez_compressed(pack,**arrays,id=ids,split=kept.split.to_numpy(dtype=str),context_index=context_i,
                        context_id=kept.context_id.to_numpy(dtype=str),context_ids=keep.context_id.to_numpy(dtype=str),
                        context_dates=keep.weather_day.to_numpy(dtype=str),document_ids=keep.document_id.to_numpy(dtype=str),
                        radar=radar,tokens=tokens,attention_mask=tokens!=0)
    keep.insert(0,'context_index',range(len(keep)))
    keep.to_csv(HERE/'contexts.csv',index=False)
    source_schema=HERE.parent/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/tables/output_schema.csv'
    schema=pd.read_csv(source_schema)[['feature']].copy()
    schema['feature']=schema.feature.replace({'coverage_2025_log1p_standardized':'coverage_nominal_log1p_standardized'})
    schema.index.name='column'
    schema.to_csv(HERE/'tabular_features.csv')
    summary={}
    for split in ('train','validation'):
        k=keep[keep.split==split]
        c=kept[kept.split==split].merge(k[['context_id','weather_day']],on='context_id',validate='many_to_one')
        n=c.weather_day.value_counts()
        summary[split]=dict(claims=len(c),county_days=len(k),distinct_dates=k.weather_day.nunique(),
                            different_documents=k.document_id.nunique(),largest_weather_day=str(n.index[0]),
                            largest_day_claims=int(n.iloc[0]),largest_day_share=float(n.iloc[0]/len(c)))
    (HERE/'data_receipt.json').write_text(json.dumps(dict(status='PASS',splits=summary,
          candidate_contexts=len(keys),matched_contexts=len(keep),matched_claims=len(kept),
          candidate_claims=len(claims),max_tokens=MAX_LEN,vocabulary_size=len(vocabulary),
          distinct_docs_truncated=sum(len(words)>MAX_LEN for words in docs.values()),
          scalar_features=115,radar_shape=list(radar.shape),sha256={p.name:sha(p) for p in [
          pack,HERE/'contexts.csv',HERE/'vocabulary.json',HERE/'tabular_features.csv',HERE/'context_keys.csv',HERE/'claim_keys.csv']},
          baseline_freeze_sha256=br['baseline_freeze_sha256']),indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':
    main()
