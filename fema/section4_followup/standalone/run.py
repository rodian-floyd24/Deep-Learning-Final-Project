"""Fit the prespecified small standalone claim severity pilot, using only train and validation."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4.neural import arrays, cpu_setup, digest, json_file, metrics, network, prediction, utc

EXPECTED_PLAN_SHA = 'b03566cea258124dcab4e7d398f192ed24c3b5177aab3fab8c1b0cce066c0f87'
RELEASE = PROJECT / 'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts'
ORIGINAL = PROJECT / 'section4/runs/neural_01'


def make_model(arm, architecture):
    model = network(architecture['hidden'], architecture['dropout'])
    if arm['link'] == 'softplus':
        nn.init.zeros_(model[-1].weight)
        nn.init.constant_(model[-1].bias, math.log(math.expm1(1)))
        model.append(nn.Softplus())
    return model


def fit(arm, seed, cfg, train, validation, reference, scale, out):
    name = arm['name']
    start = perf_counter()
    _, x, y = train
    v_ids, vx, vy = validation
    z = torch.from_numpy((y / scale).astype(np.float32))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order = torch.Generator(device='cpu').manual_seed(seed)
    model = make_model(arm, cfg['architecture'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['lr'],
                                 betas=(.9, .999), eps=1e-8, weight_decay=0, foreach=True)
    mse = nn.MSELoss()
    batch_size = cfg['optimizer']['batch_size']
    batches = math.ceil(len(y) / batch_size)
    checks = {math.ceil(k * batches / 4): k for k in range(1, 5)}
    best = float('inf')
    best_step = None
    best_epoch = None
    since_improvement = 0
    history = []
    path = out / f'{name}_seed{seed}.pt'
    replica = None

    def assess(epoch, batch, step):
        nonlocal best, best_step, best_epoch, since_improvement, replica
        raw = prediction(model, vx, scale)
        stats = metrics(vy, raw)
        epoch_fraction = epoch - 1 + batch / batches if epoch else 0.
        history.append(dict(candidate=name, seed=seed, updates=step, epoch=epoch,
                            batch_within_epoch=batch, epoch_fraction=epoch_fraction, **stats))
        if stats['rmse'] < best:
            best = stats['rmse']
            best_step = step
            best_epoch = epoch_fraction
            since_improvement = 0
            torch.save(dict(state_dict=model.state_dict(), arm=arm, target_scale=scale,
                            architecture=cfg['architecture'], seed=seed, updates=step), path)
        else:
            since_improvement += 1
        if name == 'M03_quarter' and seed == 42 and epoch == 1 and batch == batches:
            replica = float(np.max(np.abs(reference.MLP_raw.to_numpy() - raw)))
            np.testing.assert_array_equal(reference.MLP_raw.to_numpy(), raw)
        model.train()

    update = 0
    assess(0, 0, 0)
    for epoch in range(1, cfg['maximum_epochs'] + 1):
        permutation = torch.randperm(len(y), generator=order)
        for b, idx in enumerate(permutation.split(batch_size), 1):
            optimizer.zero_grad(set_to_none=True)
            mu = model(x.index_select(0, idx)).squeeze(-1)
            target = z.index_select(0, idx)
            if arm['loss'] == 'Gamma':
                mu = mu.clamp_min(1e-8)
                loss = (mu.log() + target / mu).mean()
            else:
                loss = mse(mu, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at {name} seed {seed}, step {update}')
            loss.backward()
            optimizer.step()
            update += 1
            if b in checks:
                assess(epoch, b, update)
                if since_improvement >= cfg['patience_checks']:
                    break
        if since_improvement >= cfg['patience_checks']:
            break
    reloaded = torch.load(path, map_location='cpu', weights_only=True)
    model = make_model(arm, cfg['architecture'])
    model.load_state_dict(reloaded['state_dict'])
    raw = prediction(model, vx, reloaded['target_scale'])
    stats = metrics(vy, raw)
    if stats['rmse'] != best or reloaded['updates'] != best_step:
        raise ValueError('Saved checkpoint does not reproduce the selected validation result')
    stats.update(candidate=name, seed=seed, updates=best_step, epoch_fraction=best_epoch,
                 validation_checks=len(history), last_update=update,
                 fit_seconds=perf_counter()-start, checkpoint_sha256=digest(path),
                 original_epoch1_max_abs_difference=replica)
    pd.DataFrame(history).to_csv(out / f'history_{name}_seed{seed}.csv', index=False)
    print(f'{name} seed {seed}: {best:.2f} RMSE at update {best_step} / {batches} updates per epoch.', flush=True)
    return stats, raw


def main(out):
    plan_file = HERE / 'plan.json'
    config = json.loads(plan_file.read_text())
    if digest(plan_file) != EXPECTED_PLAN_SHA:
        raise ValueError('Pilot plan hash mismatch')
    out.mkdir(exist_ok=False, parents=True)
    cpu_setup()
    development = {split: arrays(RELEASE, split, True) for split in ('train', 'validation')}
    train, validation = development['train'], development['validation']
    ids, _, vy = validation
    scale = train[2].mean(dtype=np.float64).item()
    reference = pd.read_parquet(ORIGINAL / 'validation_paired.parquet')
    np.testing.assert_array_equal(ids, reference.id)
    np.testing.assert_array_equal(vy, reference.observed)
    original_config = json.loads((ORIGINAL / 'neural_config.json').read_text())
    if original_config['source_sha256'] != digest(PROJECT / 'section4/neural.py') or original_config['target_scale'] != scale:
        raise ValueError('Reference training specification no longer matches the source')
    manifest_lines = (RELEASE / 'SHA256SUMS').read_text().splitlines()
    release_hash = {name: value for value, name in (line.split('  ', 1) for line in manifest_lines)}
    inputs = {f'data/processed/{kind}_{split}.npy': digest(RELEASE / f'data/processed/{kind}_{split}.npy')
              for split in development for kind in ('X', 'id', 'y')}
    if any(release_hash[name] != h for name, h in inputs.items()):
        raise ValueError('Development input differs from the verified release')
    receipt = dict(started_utc=utc(), plan_sha256=digest(plan_file), code_sha256=digest(Path(__file__)),
                   torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                   train_n=len(train[0]), validation_n=len(ids), target_scale=scale,
                   reference_validation_sha256=digest(ORIGINAL/'validation_paired.parquet'),
                   original_training_code_sha256=digest(PROJECT/'section4/neural.py'), release_inputs=inputs)
    json_file(out/'prespecification_receipt.json', receipt)
    result = []
    forecasts = reference[['id', 'loss_year', 'occupancy_group', 'observed', 'Gamma', 'MLP']].copy()

    def run(arm, seed):
        stats, raw = fit(arm, seed, config, train, validation, reference, scale, out)
        result.append(stats)
        tag = f"{arm['name']}_seed{seed}"
        forecasts[tag+'_raw'] = raw
        forecasts[tag] = np.maximum(0., raw)
        pd.DataFrame(result).to_csv(out/'fits.csv', index=False)

    for arm in config['candidates']:
        run(arm, config['selection_seed'])
    selected = min(result, key=lambda row: row['rmse'])
    winner = next(a for a in config['candidates'] if a['name'] == selected['candidate'])
    for seed in config['sensitivity_seeds']:
        run(winner, seed)
    forecasts.to_parquet(out/'validation_predictions.parquet', index=False)
    check = pd.read_parquet(out/'validation_predictions.parquet')
    np.testing.assert_array_equal(check.id, ids)
    for stats in result:
        tag = f"{stats['candidate']}_seed{stats['seed']}"
        np.testing.assert_array_equal(np.maximum(0., check[tag+'_raw']), check[tag])
        if metrics(vy, check[tag+'_raw'].to_numpy())['rmse'] != stats['rmse']:
            raise ValueError(f'{tag} parquet score mismatch')
    summary = dict(finished_utc=utc(), selection=selected, reference_gamma=metrics(vy, reference.Gamma.to_numpy()),
                   reference_mlp=metrics(vy, reference.MLP_raw.to_numpy()), fits=result,
                   predictions_sha256=digest(out/'validation_predictions.parquet'), parquet_replay='PASS')
    json_file(out/'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'run_01')
    main(parser.parse_args().out.resolve())
