"""Independent replay of the multi-input pilot against historical claims, original weather inputs and saved scores."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import hashlib
import json
import math
import re

import numpy as np
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parent
SOURCE=PROJECT/'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def same(a,b): np.testing.assert_array_equal(a,b)
def close(a,b): np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-7)


def check_data():
    receipt=load(ROOT/'data_receipt.json')
    for name,h in receipt['sha256'].items(): assert sha(ROOT/name)==h
    with np.load(ROOT/'pilot.npz',allow_pickle=False) as z: data={k:z[k] for k in z.files}
    context=pd.read_csv(ROOT/'contexts.csv',dtype={'county_fips':str})
    by_key=context.set_index('context_id')
    indexed=pd.read_csv(ROOT/'images/index.csv').set_index('context_id')
    text=pd.read_csv(ROOT/'text/context_text.csv').set_index('context_id')
    keys_df=pd.read_csv(ROOT/'context_keys.csv')
    keep=[k for k in keys_df.context_id if bool(indexed.at[k,'admitted']) and int(text.at[k,'text_available'])==1]
    same(keep,context.context_id)
    same(context.context_id,data['context_ids'])
    same(context.weather_day,data['context_dates'])
    same(context.document_id,data['document_ids'])
    assert len(data['id'])==len(set(data['id'])) and set(data['split'])=={'train','validation'}
    restore={}
    model=load(PROJECT/'section4_rainfall/models/run_01/development_inputs.json')
    matrix_dir=SOURCE/'data/processed'
    source_hashes={key:digest for digest,key in (l.split('  ',1) for l in (SOURCE/'SHA256SUMS').read_text().splitlines())}
    for split,allowed,cut in [('train',range(2015,2019),'2019-01-01'),('validation',range(2019,2021),'2024-01-01')]:
        selected=data['split']==split
        ids=data['id'][selected]
        for tag in ('id','y','X'):
            name=f'{tag}_{split}.npy'
            assert sha(matrix_dir/name)==source_hashes['data/processed/'+name]
        original=np.load(matrix_dir/f'id_{split}.npy')
        pos=pd.Index(original).get_indexer(ids)
        assert np.all(pos>=0)
        meta=pd.read_parquet(PROJECT/'section4_rainfall/claims/prepared'/f'metadata_{split}.parquet').set_index('id')
        # Independently recover every matching claim using only source intake fields and included county/dates.
        poss=meta[meta.intake_valid & meta.dateOfLoss.dt.year.isin(allowed) & meta.openDate.lt(cut)]
        day=poss.dateOfLoss.where(poss.dateOfLoss<poss.openDate,poss.openDate-pd.Timedelta(days=1))
        ck=poss.countyCode+'_'+day.dt.strftime('%Y%m%d')
        wanted=ck[ck.isin(context.loc[context.split==split,'context_id'])]
        same(np.sort(wanted.index.astype('int64')),np.sort(ids))
        same(wanted.loc[ids].values,data['context_id'][selected])
        ci=data['context_index'][selected]
        same(data['context_ids'][ci],data['context_id'][selected])
        same(data['split'][selected],context['split'].to_numpy()[ci])
        look=meta.loc[ids]
        assert look.dateOfLoss.dt.year.isin(allowed).all() and look.intake_valid.all()
        same(data['y'][selected],np.load(matrix_dir/f'y_{split}.npy',mmap_mode='r')[pos])
        features=np.load(matrix_dir/f'X_{split}.npy',mmap_mode='r')[pos].copy()
        p=model['coverage_transform']
        cover=np.log1p(look.coverage_nominal.to_numpy(dtype=float))
        v=np.where(np.isfinite(cover),cover,p['log1p_median'])
        features[:,p['replaced_indices']['neural']]=(v-p['log1p_mean'])/p['log1p_sd']
        for v in model['base_common_training_support']['X']['constant_columns']:
            features[:,v['index']]=v['value']
        same(features,data['X'][selected])
        cutoff=pd.to_datetime(context['intake_cutoff_utc'].to_numpy()[ci],utc=True)
        assert np.all(cutoff<=pd.to_datetime(look.openDate,utc=True).to_numpy())
        restore[split]=len(ids)
    tokens={}
    for row in context.itertuples():
        src=ROOT/row.text_path
        assert sha(src)==row.text_sha256
        tokens[row.document_id]=re.findall(r"[a-z]+(?:[-'][a-z]+)*|\d+(?:\.\d+)?",src.read_text().casefold())
    train, val=(context[context.split==s] for s in ('train','validation'))
    for c in ('weather_day','document_id','text_sha256'):assert set(train[c]).isdisjoint(val[c])
    cnt=Counter(x for doc in train.document_id.unique() for x in tokens[doc])
    ordered=sorted(cnt.items(),key=lambda i:(-i[1],i[0]))[:4094]
    vocab={'<PAD>':0,'<UNK>':1,**{key:id_ for id_,(key,_) in enumerate(ordered,2)}}
    assert vocab==load(ROOT/'vocabulary.json')
    for i,doc in enumerate(context.document_id):
        vec=[vocab.get(token,1) for token in tokens[doc][:256]]
        same(vec+[0]*(256-len(vec)),data['tokens'][i])
        same(data['attention_mask'][i],np.arange(256)<len(vec))
    assert load(ROOT/'text/audit.json')['context_text_sha256']==sha(ROOT/'text/context_text.csv')
    # Reproject all county centers with the archived per-day World File; sample original palette pixels.
    for date,rows in context.groupby('weather_day'):
        r=indexed.loc[rows.iloc[0].context_id]
        folder=ROOT/'images/source'
        source=folder/r.png_url.split('/')[-1];wld=folder/r.wld_url.split('/')[-1]
        assert sha(source)==r.png_sha256 and sha(wld)==r.wld_sha256
        with Image.open(source) as national:
            assert national.mode=='P'
            dx,ry,rx,dy,x0,y0=map(float,wld.read_text().split())
            assert rx==ry==0 and dy<0<dx
            for i,row in rows.iterrows():
                r=indexed.loc[row.context_id]
                x=round((row.longitude-x0)/dx);y=round((row.latitude-y0)/dy)
                assert (x-64,y-64)==(r.crop_left,r.crop_top)
                sub=national.crop((x-64,y-64,x+64,y+64))
                with Image.open(ROOT/row.radar_path) as chip:
                    same(sub.getpalette(),chip.getpalette())
                    ix=np.asarray(chip)
                    same(np.asarray(sub),ix)
                mask=ix!=0
                same(mask,data['radar'][i,1])
                ref=np.where(mask,(ix.astype(float)-1.)/254.,0.)
                np.testing.assert_allclose(ref,data['radar'][i,0],atol=1e-7,rtol=0)
                t=lambda name:pd.Timestamp(r[name])
                avail=max(t('png_last_modified_utc'),t('wld_last_modified_utc'),t('anchor_utc'))+pd.Timedelta(hours=1)
                assert avail==t('available_by_proxy_utc')<pd.Timestamp(row.intake_cutoff_utc)
                assert pd.Timestamp(row.issue_utc)<=pd.Timestamp(row.anchor_utc)
                assert pd.Timestamp(row.available_by_utc)<pd.Timestamp(row.intake_cutoff_utc)
    result=dict(status='PASS',pilot_sha256=sha(ROOT/'pilot.npz'),historical_claim_features_and_targets_exact=restore,
                protected_outcomes_opened=False,unique_eligible_claims=len(data['id']),unique_dates=context.weather_day.nunique(),
                unique_train_validation_document_and_date_overlap=0,vocabulary_from_training_only=True,
                vocabulary_size=len(vocab),token_sequences_and_padding_masks_verified=len(context),
                every_chip_verified_against_original_national_geo_raster=len(context),every_pack_radar_mask_and_channel_verified=True,
                radar_mtime_check='Archive last-modified and nominal composite time plus a one-hour margin, not an issuance receipt.',
                selected_document_times_and_publication_margin_verified=True)
    return result,data


def score_checks(result,data):
    folder=ROOT/'demo'
    if not (folder/'encoders.pt').is_file():
        raise FileNotFoundError('Run the demo to publish its fitted encoder checkpoint before this audit.')
    cfg=load(folder/'training_receipt.json')
    assert cfg['pilot_sha256']==result['pilot_sha256'] and cfg['validation_used_for_selection'] is False
    val=data['split']=='validation'; train=~val
    frame=pd.read_csv(folder/'validation_predictions.csv')
    scores=pd.read_csv(folder/'metrics.csv')
    same(data['id'][val],frame.id)
    same(data['context_id'][val],frame.context_id)
    close(data['y'][val],frame.observed_2025usd)
    close(data['baseline'][val],frame.hybrid);close(data['gamma'][val],frame.gamma)
    models=['gamma','hybrid','hybrid_scalar','radar','text','radar_text']
    assert set(scores.model)==set(models)
    # Date-balanced scalar and normalization reference independently calculated on training claims alone.
    train_dates=data['context_dates'][data['context_index'][train]]
    count=Counter(train_dates)
    b=data['baseline'][train];y=data['y'][train]
    calibration=sum(m*v/count[d] for m,v,d in zip(b,y,train_dates))/sum(v*v/count[d] for v,d in zip(b,train_dates))
    close(np.clip(calibration,.5,2),cfg['fitted_scalar']); close(np.mean(y),cfg['train_mean_target'])
    close(frame.hybrid*cfg['fitted_scalar'],frame.hybrid_scalar)
    train_tokens=set(data['tokens'][np.unique(data['context_index'][train])].ravel())
    assert cfg['seen_train_token_ids']==len(train_tokens)
    assert cfg['embedding_vocabulary_size']==max(1,max(train_tokens))+1
    import torch
    import torch.nn.functional as fn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sha(folder/'demo.py')==cfg['training_code_sha256']
    assert sha(folder/'encoders.pt')==cfg['checkpoint_sha256']
    saved=torch.load(folder/'encoders.pt',map_location='cpu',weights_only=True)
    same(sorted(train_tokens),saved['seen_token_ids'].numpy())
    assert sha(ROOT/'vocabulary.json')==saved['vocabulary_sha256']
    assert set(saved['states'])=={'radar','text','radar_text'}
    with torch.inference_mode():
        x=torch.from_numpy(data['radar']);t=torch.tensor(np.where(np.isin(data['tokens'],list(train_tokens)),data['tokens'],1),dtype=torch.int64)
        mask=torch.from_numpy(data['attention_mask'])
        for name,state in saved['states'].items():
            branches=[]
            if name in ('radar','radar_text'):
                u=fn.avg_pool2d(x,2)
                u=fn.max_pool2d(fn.relu(fn.conv2d(u,state['image.1.weight'],state['image.1.bias'],padding=1)),2)
                u=fn.relu(fn.conv2d(u,state['image.4.weight'],state['image.4.bias'],padding=1))
                branches.append(fn.adaptive_avg_pool2d(u,1).flatten(1))
            if name in ('text','radar_text'):
                emb=fn.embedding(t,state['embedding.weight'],padding_idx=0)
                score=fn.linear(emb,state['token_score.weight']).squeeze(-1)
                att=fn.softmax(score.masked_fill(~mask,-torch.inf),dim=1)
                branches.append((att.unsqueeze(-1)*emb).sum(dim=1))
            residual=fn.linear(torch.cat(branches,dim=1),state['head.weight'],state['head.bias']).squeeze(1)
            factor=torch.exp(math.log(2.)*torch.tanh(residual)).numpy().astype(float)
            reconstructed=data['baseline'][val]*factor[data['context_index'][val]]
            close(reconstructed,frame[name])
    result['independent_encoder_forward_replay']={'branches':sorted(saved['states']),'validation_claims':int(val.sum()),
        'checkpoint_sha256':cfg['checkpoint_sha256'],'method':'Functional PyTorch forward from serialized parameter tensors, with independent training-seen vocabulary remap.'}
    replay={}
    for model in models:
        r=scores.query("split=='validation' and model==@model").iloc[0]
        errs=(frame[model]-frame.observed_2025usd).to_list()
        rms=math.sqrt(math.fsum(v*v for v in errs)/len(errs)); mae=math.fsum(abs(v) for v in errs)/len(errs)
        close(rms,r.rmse); close(mae,r.mae); close(math.fsum(frame[model]),r.predicted_total)
        assert r.claims==len(frame)
        replay[model]={'rmse':rms,'mae':mae}
    history=pd.read_csv(folder/'training_history.csv')
    for name in ('radar','text','radar_text'):
        h=history[history.model==name]
        same(h['update'].to_numpy(),np.arange(1,cfg['epochs']+1))
        # Zero initialization of every prediction head: reconstruct first loss from train only.
        expected=math.sqrt(math.fsum((v-m)**2/count[d] for v,m,d in zip(y,b,train_dates))/len(count))
        close(expected,h.iloc[0].train_date_balanced_rmse_before_update)
    result.update(validation_metrics_recomputed=replay,training_code_sha256=sha(folder/'demo.py'),
                  training_receipt_sha256=sha(folder/'training_receipt.json'),
                  encoder_optimization_evidence='Code inspection found fixed update counts and train-indexed weather, dollar targets, scaling and date weights for optimization. First logged loss replayed for all branches. Validation used only for inference/scoring in the demo; underlying pre-existing hybrid was historically selected on overlapping validation years.',
                  validated_prediction_vectors=len(models),training_examples=len(y),validation_examples=len(frame))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-only',action='store_true')
    parser.add_argument('--use-verified-pack',action='store_true')
    args=parser.parse_args()
    if args.use_verified_pack:
        r=load(HERE/'data.json')
        assert r['pilot_sha256']==sha(ROOT/'pilot.npz') and r['status']=='PASS'
        with np.load(ROOT/'pilot.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    else:
        r,d=check_data()
        (HERE/'data.json').write_text(json.dumps(r,indent=2)+'\n')
    if not args.data_only:
        score_checks(r,d)
        (HERE/'verification.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
