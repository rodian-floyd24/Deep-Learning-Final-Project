"""Train the predeclared NFIP claim-level MLPs and replay a frozen checkpoint."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_file(path, data):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu_setup():
    # Tiny dense batches on the dual-core Intel host. Use the same CPU execution
    # policy in training, scoring and the independent checkpoint replay.
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def grid():
    return [dict(candidate_id=f'M{i:02d}', hidden=list(widths), dropout=drop, learning_rate=rate)
            for i, (widths, drop, rate) in enumerate(
                itertools.product([(10, 10), (64, 32)], [0., 0.15], [0.0003, 0.001]), 1)]


def network(hidden, dropout):
    a, b = hidden
    return nn.Sequential(nn.Linear(115, a), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout), nn.Linear(b, 1)).float()


def prediction(model, X, scale):
    model.eval()
    with torch.inference_mode():
        parts = [model(batch).squeeze(-1).numpy() for batch in X.split(4096)]
    raw = np.concatenate(parts).astype(np.float64) * scale
    if not np.isfinite(raw).all():
        raise FloatingPointError('Nonfinite raw dollar prediction')
    return raw


def metrics(y, raw):
    pred = np.maximum(0., raw)
    e = pred - y
    mse = np.mean(e * e, dtype=np.float64)
    var = np.mean((y - y.mean())**2, dtype=np.float64)
    return dict(rmse=float(np.sqrt(mse)), mae=float(np.mean(np.abs(e))),
                r2=float(1.-mse/var) if var else None, bias=float(e.mean()),
                aggregate_ratio=float(pred.sum()/y.sum()),
                observed_total=float(y.sum()), predicted_total=float(pred.sum()),
                negative_fraction=float(np.mean(raw < 0)), raw_minimum=float(raw.min()))


def arrays(root, split, with_target):
    folder = root / 'data/processed'
    ids = np.load(folder/f'id_{split}.npy', allow_pickle=False)
    X = np.load(folder/f'X_{split}.npy', allow_pickle=False)
    n = {'train':98832, 'validation':7805, 'test':46414}[split]
    if X.dtype != np.float32 or X.shape != (n,115) or not np.isfinite(X).all():
        raise ValueError('Invalid neural input matrix: '+split)
    if ids.shape != (n,) or ids.dtype != np.int64 or np.unique(ids).size != n:
        raise ValueError('Invalid claim identity vector: '+split)
    y = None
    if with_target:
        if split not in ('train','validation'):
            raise ValueError('Neural development cannot load the test target')
        y = np.load(folder/f'y_{split}.npy', allow_pickle=False)
        if y.shape != (n,) or y.dtype != np.float64 or not np.isfinite(y).all() or not (y>0).all():
            raise ValueError('Invalid development target: '+split)
    return ids, torch.from_numpy(X), y


def configuration(root, scale):
    manifest = root/'artifacts/preprocessing_manifest.json'
    return dict(started_utc=utc(), release_root=str(root.resolve()), framework='PyTorch',
                framework_version=str(torch.__version__), python_version=platform.python_version(),
                numpy_version=np.__version__, device='cpu', platform=platform.platform(),
                processor=platform.processor(), logical_cpu_count=os.cpu_count(),
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                framework_build=torch.__config__.show(), deterministic_algorithms=True, input_dtype='float32',
                parameter_dtype='float32', metrics_dtype='float64', scale_dtype='float64',
                source_sha256=digest(Path(__file__)), preprocessing_manifest_sha256=digest(manifest),
                ordered_features=json.loads(manifest.read_text())['feature_names'],
                target_scale=scale, target='2025 USD, positive observed building payment',
                hidden_activation='ReLU', scalar_output='linear', initialization='torch.nn.Linear.reset_parameters default',
                dropout='after each ReLU, disabled in evaluation', loss='unweighted MSE on y / training_mean',
                optimizer='Adam', adam_betas=[.9,.999], adam_eps=1e-8, weight_decay=0,
                batch_size=256, drop_last=False, inference_chunk_rows=4096, n_epochs_max=150, patience=12,
                min_delta=0, epoch_selection='strict decrease in full-precision projected validation dollar RMSE; earliest tie',
                selection='minimum unrounded best validation RMSE, then fewer parameters, then candidate ID',
                projection='finite raw dollars = training mean times linear output; scored dollars = maximum(0, raw)',
                seeds={'selection':[42], 'sensitivity':[43,44], 'final':42,
                       'policy':'Python, NumPy, torch CPU initializer/dropout RNG and independent CPU shuffle generator all seeded with fit seed.'},
                candidates=grid(), refit_after_selection=False)


def save_checkpoint(path, model, candidate, seed, epoch, scale):
    tmp = path.with_suffix('.partial')
    torch.save(dict(state_dict=model.state_dict(), candidate=candidate, seed=seed, epoch=epoch, scale=scale), tmp)
    tmp.replace(path)


def load_checkpoint(path):
    info = torch.load(path, map_location='cpu', weights_only=True)
    cfg = info['candidate']
    model = network(cfg['hidden'],cfg['dropout'])
    model.load_state_dict(info['state_dict'])
    model.eval()
    return model, info


def append_epoch(out, row):
    p = out/'learning_history.csv'
    exists = p.exists()
    with p.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def fit_one(out, dev, config, cand, seed, role):
    started=perf_counter()
    _, X, y = dev['train']
    scale = config['target_scale']
    y_scaled = torch.from_numpy((y/scale).astype(np.float32))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order_generator = torch.Generator(device='cpu').manual_seed(seed)
    model = network(cand['hidden'], cand['dropout'])
    opt = torch.optim.Adam(model.parameters(), lr=cand['learning_rate'], betas=tuple(config['adam_betas']),
                           eps=config['adam_eps'], weight_decay=0, foreach=True)
    loss_fn = nn.MSELoss(reduction='mean')
    best = float('inf')
    best_epoch = 0
    path = out/'checkpoints'/f"{cand['candidate_id']}_seed{seed}.pt"
    info = dict(**cand, seed=seed, role=role, parameter_count=sum(p.numel() for p in model.parameters()),
                model_path=str(path.relative_to(out)), best_validation_rmse=None, best_epoch=None, epochs=0)
    try:
        for epoch in range(1,config['n_epochs_max']+1):
            tick=perf_counter()
            model.train()
            permutation=torch.randperm(len(y), generator=order_generator)
            count=0
            total_loss=0.
            for indices in permutation.split(config['batch_size']):
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(model(X.index_select(0,indices)).squeeze(-1), y_scaled.index_select(0,indices))
                loss.backward()
                opt.step()
                count += indices.numel()
                total_loss += loss.item()*indices.numel()
            if count != len(y) or not np.isfinite(total_loss):
                raise FloatingPointError('Incomplete or nonfinite training epoch')
            row=dict(candidate_id=cand['candidate_id'], seed=seed, role=role, epoch=epoch,
                     training_scaled_mse=total_loss/count, train_rows=count)
            for split, (_, xx, yy) in dev.items():
                measures=metrics(yy,prediction(model,xx,scale))
                row.update({split+'_'+k:v for k,v in measures.items()})
            value=row['validation_rmse']
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite validation RMSE')
            if value < best:
                best, best_epoch=value, epoch
                save_checkpoint(path,model,cand,seed,epoch,scale)
            elapsed=perf_counter()-started
            row.update(epoch_seconds=perf_counter()-tick,elapsed_seconds=elapsed,best_epoch_so_far=best_epoch,
                       epochs_without_improvement=epoch-best_epoch)
            append_epoch(out,row)
            info.update(epochs=epoch,best_validation_rmse=best,best_epoch=best_epoch)
            print(f"{cand['candidate_id']} seed {seed}, epoch {epoch}: validation RMSE {value:,.2f}, best epoch {best_epoch}",flush=True)
            if epoch-best_epoch >= config['patience']:
                break
        info.update(status='eligible', stop_reason='patience' if epoch-best_epoch>=config['patience'] else 'epoch cap',
                    checkpoint_sha256=digest(path), failure_reason=None)
    except (FloatingPointError, RuntimeError) as exc:
        info.update(status='failed', stop_reason='failure',failure_reason=f'{type(exc).__name__}: {exc}')
    info['fit_seconds']=perf_counter()-started
    return info


def save_predictions(path, ids, raw, y=None):
    data=dict(id=ids,raw_prediction=raw,prediction=np.maximum(0.,raw))
    if y is not None:
        data['observed']=y
    pd.DataFrame(data).to_parquet(path,index=False)


def train(root,out):
    root,out=Path(root).resolve(),Path(out).resolve()
    cpu_setup()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'neural_config.json').exists():
        raise FileExistsError('Neural run already initialized; provide a new run directory')
    (out/'checkpoints').mkdir(); (out/'predictions').mkdir(exist_ok=True)
    dev={s:arrays(root,s,True) for s in ['train','validation']}
    scale=dev['train'][2].mean(dtype=np.float64).item()
    cfg=configuration(root,scale)
    json_file(out/'neural_config.json',cfg)
    config_sha=digest(out/'neural_config.json')
    (out/'neural_config.sha256').write_text(config_sha+'  neural_config.json\n')
    fits=[]
    def run_one(cand,seed,role):
        row=fit_one(out,dev,cfg,cand,seed,role)
        fits.append(row)
        json_file(out/'fit_results.json',fits)
        return row

    for cand in cfg['candidates']:
        run_one(cand,42,'selection')
    eligible=[r for r in fits if r['status']=='eligible']
    if not eligible:
        raise RuntimeError('No eligible neural checkpoints; inspect fit_results.json')
    winner=min(eligible,key=lambda r:(r['best_validation_rmse'],r['parameter_count'],r['candidate_id']))
    shutil.copyfile(out/winner['model_path'],out/'winner.pt')
    cand=next(c for c in cfg['candidates'] if c['candidate_id']==winner['candidate_id'])
    sensitivity=[winner]+[run_one(cand,s,'sensitivity') for s in (43,44)]
    pd.DataFrame(sensitivity).to_csv(out/'seed_sensitivity.csv',index=False)
    model,info=load_checkpoint(out/'winner.pt')
    if info['seed']!=42 or info['epoch']!=winner['best_epoch'] or digest(out/'winner.pt')!=winner['checkpoint_sha256']:
        raise ValueError('Selected checkpoint identity mismatch')
    for s,(ids,xx,yy) in dev.items():
        raw=prediction(model,xx,scale)
        save_predictions(out/f'predictions/{s}.parquet',ids,raw,yy)
        if s=='validation':
            val_metrics=metrics(yy,raw)
    if val_metrics['rmse']!=winner['best_validation_rmse']:
        raise ValueError('Saved checkpoint does not reproduce selected validation RMSE')
    selected=dict(winner,target_scale=scale,search_seconds=sum(r['fit_seconds'] for r in fits if r['role']=='selection'),
                  sensitivity_seconds=sum(r['fit_seconds'] for r in fits if r['role']=='sensitivity'),
                  validation_metrics=val_metrics,model_path='winner.pt',config_sha256=config_sha,
                  validation_predictions_sha256=digest(out/'predictions/validation.parquet'))
    if digest(out/'neural_config.json')!=config_sha:
        raise ValueError('Neural configuration changed during training')
    json_file(out/'selected.json',selected)
    return selected


def replay_or_forecast(root,out,test=False):
    root,out=Path(root),Path(out)
    cpu_setup()
    selected=json.loads((out/'selected.json').read_text())
    weights=out/selected['model_path']
    if digest(weights)!=selected['checkpoint_sha256'] or selected['seed']!=42:
        raise ValueError('Checkpoint identity differs from the seed-42 selection')
    if test:
        freeze=json.loads((out/'neural_freeze.json').read_text())
        if freeze['model_sha256']!=digest(weights) or freeze['test_evaluated'] is not False:
            raise ValueError('Cannot infer test predictions without matching pre-test freeze')
    model, info=load_checkpoint(weights)
    split='test' if test else 'validation'
    ids,X,_=arrays(root,split,False)
    tick=perf_counter()
    raw=prediction(model,X,info['scale'])
    seconds=perf_counter()-tick
    path=out/'predictions'/f'{split}.parquet'
    if test:
        if path.exists():raise FileExistsError('Test predictions exist; use the saved predictions')
        save_predictions(path,ids,raw)
        json_file(out/'test_inference.json',dict(inference_seconds=seconds,model_sha256=digest(weights),
                                                predictions_sha256=digest(path),n=len(ids),torch_threads=1,
                                                scope='CPU forward pass including batching and conversion to raw 2025 dollars.'))
    else:
        if digest(path)!=selected['validation_predictions_sha256']:
            raise ValueError('Reference validation predictions changed')
        reference=pd.read_parquet(path)
        np.testing.assert_array_equal(ids,reference['id'])
        np.testing.assert_allclose(raw,reference.raw_prediction,rtol=1e-7,atol=1e-5)
        np.testing.assert_allclose(np.maximum(0.,raw),reference.prediction,rtol=1e-7,atol=1e-5)
        json_file(out/'validation_replay.json',dict(status='PASS',n=len(ids),model_sha256=digest(weights),
            max_abs_difference_usd=float(np.max(np.abs(raw-reference.raw_prediction.to_numpy()))),
            rtol=1e-7,atol_dollars=1e-5,elapsed_seconds=seconds,process_id=os.getpid(),utc=utc()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['replay','predict-test'])
    ap.add_argument('--release-root',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args()
    replay_or_forecast(args.release_root,args.run,test=args.mode=='predict-test')
