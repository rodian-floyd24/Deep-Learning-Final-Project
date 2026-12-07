"""Fit the three historical storm-weather corrections and publish sealed feature-only forecasts."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
sys.path.insert(0, str(PROJECT))
from section4_multimodal.demo import demo as pilot

D = HERE / 'design.json'
INPUT = STUDY / 'inputs'
BRANCHES = ('text', 'radar', 'both')
NETWORK_BRANCH = {'text': 'text', 'radar': 'radar', 'both': 'radar_text'}
BLOCK = 16
REQUIRED = {'id','storm','split','context_index','baseline','context_ids','radar','tokens','attention_mask'}
OPTIONAL_FEATURES = {'context_id','context_dates','document_ids','gamma','county_fips','dateOfLoss'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def put(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False)+'\n')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def source_hashes():
    return {k:sha(p) for k,p in {'experiment.py':Path(__file__), 'design.json':D,
                                  'pilot/demo.py':Path(pilot.__file__), 'study/protocol.json':STUDY/'protocol.json'}.items()}


def load_npz(path, heldout):
    required = REQUIRED if heldout else REQUIRED | {'y'}
    with np.load(path, allow_pickle=False) as z:
        require(required.issubset(z.files), 'Required input entries missing')
        require(set(z.files) <= required | OPTIONAL_FEATURES, 'Unexpected input entries')
        a={key:z[key] for key in required}
    for name in ['storm','split','context_ids']:
        a[name]=a[name].astype(str)
    ids=a['id']
    ix=a['context_index']
    ctx=a['context_ids']
    require(ids.ndim==1 and ids.size and np.issubdtype(ids.dtype,np.integer) and len(np.unique(ids))==len(ids),'Invalid claim IDs')
    for key in ['storm','split','baseline','context_index']:
        require(a[key].shape==ids.shape, f'Wrong claim-level shape: {key}')
    require(ctx.ndim==1 and len(ctx)==len(set(ctx)) and np.all(ctx!=''),'Invalid context identifiers')
    require(np.issubdtype(ix.dtype,np.integer) and len(ctx)>0 and (ix>=0).all() and (ix<len(ctx)).all(), 'Context indices outside table')
    require(np.all(a['storm']!='') and np.isfinite(a['baseline']).all() and np.min(a['baseline'])>0,'Invalid baseline forecasts or missing storm')
    radar=a['radar']
    require(radar.ndim==4 and radar.shape[:2]==(len(ctx),2) and radar.shape[2]==radar.shape[3] and radar.shape[2]>=8,
            'Expected square two-channel radar images')
    for start in range(0,len(radar),BLOCK):
        tile=radar[start:start+BLOCK]
        sig=tile[:,0]; mask=tile[:,1]
        require(np.isfinite(tile).all() and (sig>=0).all() and (sig<=1).all() and
                np.isin(mask,[0,1]).all() and (sig[mask==0]==0).all(),'Invalid normalized reflectivity or mask')
    seq=a['tokens'];mask=a['attention_mask']
    require(seq.ndim==2 and seq.shape[0]==len(ctx) and mask.shape==seq.shape and mask.dtype==bool and
            np.array_equal(mask,seq!=0) and np.issubdtype(seq.dtype,np.integer) and seq.min()>=0 and mask.any(axis=1).all(),
            'Invalid tokenization or padding mask')
    if heldout:
        require(set(a['split'])=={'test'},'Expected held-out test period')
    else:
        require(set(a['split'])=={'train','validation'} and a['y'].shape==ids.shape and np.isfinite(a['y']).all() and
                a['y'].min()>0,'Bad development partition or labels')
        tr=a['split']=='train'; va=~tr
        require(not set(a['storm'][tr]) & set(a['storm'][va]),'Train and validation storm overlap')
        require(not set(ix[tr]) & set(ix[va]),'Train and validation context overlap')
    return a


def weights_by_storm(labels):
    _, groups, counts=np.unique(labels,return_inverse=True,return_counts=True)
    return 1./(len(counts)*counts[groups])


def metrics(y, pred, storms):
    y,pred=np.asarray(y,dtype=float),np.asarray(pred,dtype=float)
    errors=pred-y
    sq=errors**2
    names,group,n=np.unique(storms,return_inverse=True,return_counts=True)
    mses=np.bincount(group,weights=sq,minlength=len(n))/n
    return dict(n=len(y),storms=len(names),claim_rmse=float(np.sqrt(sq.mean())),
                storm_rmse=float(np.sqrt(mses.mean())),mean_per_storm_rmse=float(np.sqrt(mses).mean()),
                claim_mae=float(abs(errors).mean()),observed_total=float(y.sum()),predicted_total=float(pred.sum()))


def seen_tokens(a,train):
    ci=np.unique(a['context_index'][train])
    seen=np.unique(a['tokens'][ci])
    n=int(max(seen.max(),1))+1
    require(n<=100_000,'Unexpected token vocabulary size')
    return n,seen


def tensors(a,seen):
    token_ids=np.where((a['tokens']==0) | np.isin(a['tokens'],seen),a['tokens'],1)
    return (torch.as_tensor(a['radar'],dtype=torch.float32),
            torch.as_tensor(token_ids,dtype=torch.long),
            torch.as_tensor(a['attention_mask'],dtype=torch.bool))


def shared_network(branch,n,seed):
    # Reuse precisely the same starting context features across the one- and two-modality heads.
    torch.manual_seed(seed)
    network=pilot.WeatherCorrection(NETWORK_BRANCH[branch],n)
    if branch=='both':
        torch.manual_seed(seed)
        matched_text=pilot.WeatherCorrection('text',n)
        network.embedding.load_state_dict(matched_text.embedding.state_dict())
        network.token_score.load_state_dict(matched_text.token_score.state_dict())
    return network


def batch(tensors_in,idx):
    return tuple(t.index_select(0,idx) for t in tensors_in)


def per_claim(network,tensors_in,context_indices,baseline):
    network.eval()
    req,inv=np.unique(context_indices,return_inverse=True)
    values=[]
    with torch.no_grad():
        for start in range(0,len(req),BLOCK):
            c=torch.as_tensor(req[start:start+BLOCK],dtype=torch.long)
            values.append(network(*batch(tensors_in,c)).double().numpy())
    factors=np.concatenate(values)
    require(np.isfinite(factors).all() and factors.min()>=.5-1e-6 and factors.max()<=2.+1e-6,'Invalid forecast multiplier')
    return baseline*factors[inv]


def sufficient_statistics(a, train):
    # For each context with multiplier f, sum_i w_i (f*b_i-y_i)^2 = A*f^2 - 2B*f + C.
    # Accumulating its gradients in context blocks is identical in real arithmetic to a full claim batch.
    idx=a['context_index'][train]
    c,group=np.unique(idx,return_inverse=True)
    y=a['y'][train].astype(float)
    w=weights_by_storm(a['storm'][train])
    scale=float(y.mean()); b=a['baseline'][train]/scale; y=y/scale
    coef=[np.bincount(group,weights=x,minlength=len(c)) for x in [w*b*b,w*b*y,w*y*y]]
    # Direct equality at two nonuniform sets of context factors also catches index mistakes.
    for f in [np.ones(len(c)),np.linspace(.5,2.,len(c))]:
        np.testing.assert_allclose(np.dot(w,(b*f[group]-y)**2),
                                   np.sum(coef[0]*f*f-2*coef[1]*f+coef[2]),rtol=1e-12,atol=1e-12)
    scalar=float(np.clip(np.sum(coef[1])/np.sum(coef[0]),.5,2))
    return c, tuple(torch.from_numpy(v) for v in coef), scale, scalar


def fit_branch(branch, a, val, tensor_data, train_contexts, coeffs, scale, n, design):
    network=shared_network(branch,n,design['seed'])
    opt=torch.optim.AdamW(network.parameters(),lr=design['learning_rate'],weight_decay=design['weight_decay'])
    candidates=design['checkpoint_candidates'];final_step=design['epochs']
    history=[];selected=None;best=None;best_step=None;fixed=None
    baseline=a['baseline'][val].astype(float);y=a['y'][val];storms=a['storm'][val]
    c=torch.as_tensor(train_contexts,dtype=torch.long)
    for step in range(final_step+1):
        if step in candidates:
            p=per_claim(network,tensor_data,a['context_index'][val],baseline)
            if step==0:
                np.testing.assert_array_equal(p,baseline)
            record=metrics(y,p,storms)
            history.append(dict(model=branch,step=step,**record))
            if best is None or record['storm_rmse']<best:
                best=record['storm_rmse'];best_step=step;selected=deepcopy(network.state_dict())
        if step==final_step:
            fixed=deepcopy(network.state_dict())
            break
        opt.zero_grad(set_to_none=True); network.train()
        train_loss=0.
        for start in range(0,len(c),BLOCK):
            indexes=c[start:start+BLOCK]
            A,B,C=[coef[start:start+BLOCK] for coef in coeffs]
            f=network(*batch(tensor_data,indexes)).double()
            if step==0: require(torch.all(f==1),'Changed zero-step initialization')
            loss=(A*f.square()-2*B*f+C).sum()
            require(torch.isfinite(loss).item(),'Nonfinite training loss')
            loss.backward(); train_loss+=float(loss.detach().item())
        require(train_loss>=-1.e-10,'Negative full-batch squared loss')
        opt.step()
        if step==0 or step+1==final_step:
            print(f'{branch}: update {step+1}/{final_step}, train pre-update storm RMSE {scale*np.sqrt(max(0.,train_loss)):,.2f}',flush=True)
    return selected, fixed, int(best_step), history


def forecast_rows(a,mask,saved):
    seen=saved['seen_token_ids'].numpy()
    tensor_data=tensors(a,seen)
    b=a['baseline'][mask].astype(float)
    ix=a['context_index'][mask]
    df=pd.DataFrame({'id':a['id'][mask],'storm':a['storm'][mask],'context_id':a['context_ids'][ix],
                     'baseline':b,'scalar':b*saved['scalar']})
    for key in BRANCHES:
        model=pilot.WeatherCorrection(NETWORK_BRANCH[key],saved['vocabulary_size'])
        for suffix,name in [('', 'selected'),('_step12','fixed')]:
            model.load_state_dict(saved[name][key])
            df[key+suffix]=per_claim(model,tensor_data,ix,b)
    return df


def freeze_check(run,vocab):
    freeze=read(run/'model_freeze.json')
    require(freeze['source_sha256']==source_hashes() and freeze['vocabulary_sha256']==sha(vocab),'Source/vocabulary changed since fit')
    for name,h in freeze['files_sha256'].items():
        require(sha(run/name)==h,'Frozen artifact changed: '+name)
    state=torch.load(run/'models.pt',map_location='cpu',weights_only=True)
    return state,freeze


def fit_run(args):
    require(not args.run.exists(),'Choose a new empty run path')
    design=read(D); sources=source_hashes(); dh=sha(args.development); vh=sha(args.vocabulary)
    a=load_npz(args.development,False)
    tr=a['split']=='train';va=~tr
    n,seen=seen_tokens(a,tr)
    vocab=read(args.vocabulary)
    require(vocab['<PAD>']==0 and vocab['<UNK>']==1 and a['tokens'].max()<len(vocab),'Vocabulary mismatch')
    tensor_data=tensors(a,seen);c,coef,scale,scalar=sufficient_statistics(a,tr)
    chosen={};fixed={};steps={};history=[]
    for kind in BRANCHES:
        chosen[kind],fixed[kind],steps[kind],rows=fit_branch(kind,a,va,tensor_data,c,coef,scale,n,design)
        history.extend(rows)
    saved=dict(vocabulary_size=n,seen_token_ids=torch.from_numpy(seen.astype(np.int64)),selected=chosen,fixed=fixed,scalar=scalar)
    forecasts=forecast_rows(a,va,saved)
    forecasts['observed']=a['y'][va]
    forecasts_columns=[x for x in forecasts if x not in ['id','storm','context_id','observed']]
    allmetrics=[dict(model=k,**metrics(a['y'][va],forecasts[k],a['storm'][va])) for k in forecasts_columns]
    for r in allmetrics:
        if r['model'] in BRANCHES:
            by_step=[v for v in history if v['model']==r['model']]
            expected=min(by_step,key=lambda v:(v['storm_rmse'],v['step']))
            require(expected['step']==steps[r['model']] and expected['storm_rmse']==r['storm_rmse'],'Checkpoint selection unreproducible')
    require(sources==source_hashes() and dh==sha(args.development) and vh==sha(args.vocabulary),'Source/input changed while fitting')
    with tempfile.TemporaryDirectory(dir=args.run.parent,prefix='.development-') as tmp:
        stage=Path(tmp)/'run';stage.mkdir()
        torch.save(saved,stage/'models.pt')
        np.save(stage/'development_ids.npy',a['id'])
        forecasts.to_parquet(stage/'validation_pairs.parquet',index=False)
        pd.DataFrame(allmetrics).to_csv(stage/'validation_metrics.csv',index=False)
        pd.DataFrame(history).to_csv(stage/'checkpoint_selection.csv',index=False)
        cohort={name:dict(n=int(mask.sum()),contexts=len(np.unique(a['context_index'][mask])),
                          storms=sorted(set(a['storm'][mask])),storm_counts={k:int(v) for k,v in pd.Series(a['storm'][mask]).value_counts().items()})
                for name,mask in [('train',tr),('validation',va)]}
        freeze=dict(frozen_utc=now(),selected_steps=steps,files_sha256={p.name:sha(p) for p in stage.iterdir()},
                    design=design,source_sha256=sources,vocabulary_sha256=vh,development_sha256=dh,
                    vocabulary_size=n,train_used_ids=int(len(seen)),scalar=scalar,cohorts=cohort,
                    radar_shape=list(a['radar'].shape[1:]),text_sequence_length=a['tokens'].shape[1],
                    torch=str(torch.__version__),heldout_payments_accessed=False)
        put(stage/'model_freeze.json',freeze)
        stage.rename(args.run)
    print('Frozen selected steps',steps,flush=True)


def replay(args):
    saved,freeze=freeze_check(args.run,args.vocabulary)
    require(freeze['development_sha256']==sha(args.development),'Development features differ')
    a=load_npz(args.development,False)
    va=a['split']=='validation'; rep=forecast_rows(a,va,saved)
    ref=pd.read_parquet(args.run/'validation_pairs.parquet')
    max_abs=0.
    for key in rep:
        np.testing.assert_array_equal(rep[key],ref[key])
        if pd.api.types.is_float_dtype(rep[key]): max_abs=max(max_abs,float(np.abs(rep[key]-ref[key]).max()))
    record=dict(status='PASS',model_freeze_sha256=sha(args.run/'model_freeze.json'),validation_rows=len(rep),vectors=8,
                max_abs_difference=max_abs,fresh_process=True,validation_pairs_sha256=sha(args.run/'validation_pairs.parquet'))
    path=args.run/'validation_replay.json'
    if path.exists():require(read(path)==record,'Earlier validation replay differs')
    else:put(path,record)
    print('Validation forecasts reproduced exactly',len(rep),flush=True)


def issue(args):
    saved,freeze=freeze_check(args.run,args.vocabulary)
    out=args.run/'heldout_forecasts.parquet';receipt=args.run/'heldout_receipt.json';replay_path=args.run/'validation_replay.json'
    require(not out.exists() and not receipt.exists(),'Held-out forecasts already exist')
    require(read(replay_path)['status']=='PASS' and read(replay_path)['model_freeze_sha256']==sha(args.run/'model_freeze.json'),
            'Independent validation replay required')
    h=sha(args.features); a=load_npz(args.features,True); groups=set(a['storm'])
    for prior in freeze['cohorts'].values():
        require(not groups.intersection(prior['storms']),'Held-out storm entered historical fitting or selection')
    require(not np.intersect1d(a['id'],np.load(args.run/'development_ids.npy',allow_pickle=False)).size,'Held-out IDs overlap historical cohorts')
    require(list(a['radar'].shape[1:])==freeze['radar_shape'] and a['tokens'].shape[1]==freeze['text_sequence_length'],'Context dimensions changed')
    vocab=read(args.vocabulary);require(a['tokens'].max()<len(vocab),'Unregistered token ID')
    frame=forecast_rows(a,np.ones(len(a['id']),dtype=bool),saved)
    require(h==sha(args.features),'Held-out features changed during forecast')
    with tempfile.TemporaryDirectory(dir=args.run,prefix='.forecasts-') as tmp:
        p=Path(tmp)/out.name; frame.to_parquet(p,index=False)
        require(pd.read_parquet(p).equals(frame),'Held-out forecast serialization mismatch')
        r=Path(tmp)/receipt.name
        put(r,dict(created_utc=now(),feature_only=True,forecasts_sha256=sha(p),model_freeze_sha256=sha(args.run/'model_freeze.json'),
            validation_replay_sha256=sha(replay_path),features_sha256=h,vocabulary_sha256=sha(args.vocabulary),
            n_claims=len(frame),storms=sorted(groups),selected_steps=freeze['selected_steps'],columns=list(frame)))
        os.link(p,out);os.link(r,receipt)
    print('Committed feature-only forecasts',len(frame),sorted(groups),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['fit','replay','predict'])
    p.add_argument('--run',type=Path,default=HERE/'run_01')
    p.add_argument('--development',type=Path,default=INPUT/'development.npz')
    p.add_argument('--features',type=Path,default=INPUT/'test_features.npz')
    p.add_argument('--vocabulary',type=Path,default=INPUT/'vocabulary.json')
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    {'fit':fit_run,'replay':replay,'predict':issue}[args.action](args)
