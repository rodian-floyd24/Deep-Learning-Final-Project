"""Replay the frozen no-rain hybrid for the named-storm roster; do not open held-out outcomes."""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from roster import HERE, PREPARED, PROJECT, RELEASE, digest, write_json

sys.path.insert(0,str(PROJECT))
from section4_large_claims.models import experiment as prior


def source_hashes():
    release_hashes = {}
    for line in (RELEASE.parents[1] / 'SHA256SUMS').read_text().splitlines():
        check, name = line.split(maxsplit=1)
        if name.startswith('data/processed/'):
            release_hashes[Path(name).name] = check
    return release_hashes


def take(ids, keys):
    index = pd.Index(ids)
    rows = index.get_indexer(keys)
    if not index.is_unique or (rows < 0).any() or not pd.Index(rows).is_unique:
        raise ValueError('Claim ID mapping is ambiguous or incomplete.')
    return rows


def arrays(name):
    return PREPARED if name == 'fresh' else RELEASE


def frames(roster):
    for name in ['train','validation','test','fresh']:
        held = roster.split.eq('test')
        mask = ((held & roster.loss_date.dt.year.eq(2024)) if name == 'fresh' else
                (roster.split.eq(name) & ~roster.loss_date.dt.year.eq(2024)))
        yield name, roster.loc[mask]


def main():
    design = prior.verify_original()
    state = prior.load_baseline()
    roster = pd.read_parquet(HERE / 'roster.parquet',columns=['id','split','loss_date'])
    release = source_hashes()
    fresh = json.loads((PREPARED / 'fresh_manifest.json').read_text())
    assert digest(RELEASE / 'cohort.parquet') == release['cohort.parquet']
    assert digest(PREPARED / 'metadata_fresh.parquet') == fresh['metadata']['file_sha256']
    hist = pd.read_parquet(RELEASE / 'cohort.parquet',columns=['id','totalBuildingInsuranceCoverage'])
    cov = pd.to_numeric(hist.pop('totalBuildingInsuranceCoverage'),errors='coerce')
    hist['coverage_nominal'] = cov.where(np.isfinite(cov) & cov.ge(0))
    recent = pd.read_parquet(PREPARED / 'metadata_fresh.parquet',columns=['id','coverage_nominal'])
    metadata = pd.concat([hist,recent],ignore_index=True).set_index('id',verify_integrity=True)
    audit = {}
    dev, heldout = [], []
    for name, records in frames(roster):
        keys = records.id.to_numpy(np.int64)
        folder = arrays(name)
        expected = fresh['input_sha256'] if name == 'fresh' else release
        selected = ['id','X','X_classical']
        if name in ('train','validation'):
            selected.append('y')
        paths = {kind:folder / f'{kind}_{name}.npy' for kind in selected}
        checks = {p.name:digest(p) for p in paths.values()}
        assert all(checks[p.name] == expected[p.name] for p in paths.values())
        ids = np.load(paths['id'],mmap_mode='r',allow_pickle=False)
        rows = take(ids,keys)
        data = {'ids':keys,'meta':metadata.loc[keys].reset_index()}
        for prefix, key, width, dtype in [('X','X',115,np.float32),('X_classical','classical',108,float)]:
            full = np.load(paths[prefix],mmap_mode='r',allow_pickle=False)
            assert full.shape == (len(ids),width)
            data[key] = np.ascontiguousarray(full[rows],dtype=dtype)
            assert np.isfinite(data[key]).all()
        gamma, baseline = prior.predict_baseline(data,design,state)
        frame = pd.DataFrame({'id':keys,'baseline':baseline,'gamma':gamma})
        audit[name] = dict(rows=len(keys),input_sha256=checks)
        if name in ('train','validation'):
            y = np.load(paths['y'],mmap_mode='r',allow_pickle=False)[rows]
            assert np.isfinite(y).all() and y.min() > 0
            frame['y'] = y
            dev.append(frame)
        else:
            heldout.append(frame)
        if name in ('validation','fresh'):
            refpath = prior.OLD / ('validation_predictions.parquet' if name == 'validation' else 'fresh/predictions.parquet')
            ref = pd.read_parquet(refpath,columns=['id','hybrid_none','gamma_none'])
            paired = ref.merge(frame[['id','baseline','gamma']],on='id',validate='one_to_one')
            assert len(paired)
            np.testing.assert_allclose(paired.hybrid_none,paired.baseline,rtol=1e-7,atol=.01)
            np.testing.assert_allclose(paired.gamma_none,paired.gamma,rtol=1e-10,atol=1e-7)
            audit[name]['replay'] = {'n':len(paired),'saved_feature_prediction_sha256':digest(refpath),
                                      'max_abs_diff_hybrid_usd':float((paired.hybrid_none-paired.baseline).abs().max()),
                                      'max_abs_diff_gamma_usd':float((paired.gamma_none-paired.gamma).abs().max())}
    files = {}
    for data, mask, name in [(dev,roster.split.ne('test'),'development'),(heldout,roster.split.eq('test'),'test_forecasts')]:
        out = pd.concat(data,ignore_index=True).set_index('id',verify_integrity=True).loc[roster.loc[mask,'id']].reset_index()
        path = HERE / (name + '.parquet')
        temp = path.with_suffix('.partial')
        out.to_parquet(temp,index=False)
        temp.replace(path)
        files[path.name] = digest(path)
    write_json(HERE / 'baseline_receipt.json',{'original_no_rain_hybrid_freeze_sha256':prior.OLD_FREEZE,'files':files,
                'source_cohort_sha256':release['cohort.parquet'],'roster_sha256':digest(HERE / 'roster.parquet'),'partitions':audit})
    print({name:part.get('replay',{}).get('n',0) for name,part in audit.items()})


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        main()
