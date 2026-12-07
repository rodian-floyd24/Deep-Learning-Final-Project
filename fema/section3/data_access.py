"""Exact row-order validation and split-restricted access to the verified classical inputs."""
import numpy as np
import pandas as pd
from section3.release_contract import SPLITS

META = ['id','split','dateOfLoss','loss_year','countyCode','occupancy_group']


def checked_part(X, y, ids, meta, assignments, split, contract):
    n, first_year, last_year = contract
    if X.shape != (n,108) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError(f'{split}: invalid released classical matrix')
    if y.shape != (n,) or y.dtype != np.float64 or not (np.isfinite(y).all() and (y > 0).all()):
        raise ValueError(f'{split}: expected finite positive float64 dollar payments')
    if ids.shape != (n,) or ids.dtype != np.int64 or not pd.Index(ids).is_unique:
        raise ValueError(f'{split}: invalid claim IDs')
    for table in [meta, assignments]:
        if not np.array_equal(table.id, ids) or not table.split.eq(split).all():
            raise ValueError(f'{split}: metadata IDs or split assignments disagree with release row order')
    year = meta.dateOfLoss.dt.year
    if (not np.array_equal(y, meta.target_2025) or not year.between(first_year,last_year).all()
        or not np.array_equal(meta.loss_year,year) or not np.array_equal(assignments.dateOfLoss,meta.dateOfLoss)):
        raise ValueError(f'{split}: dates or target alignment disagree')
    return {'X':np.asarray(X,dtype=np.float64), 'y':y, 'id':ids, 'meta':meta[META].reset_index(drop=True)}


def read_partition(root, split):
    data = root/'data/processed'
    ids = np.load(data/f'id_{split}.npy', allow_pickle=False)
    y = np.load(data/f'y_{split}.npy', allow_pickle=False)
    X = np.load(data/f'X_classical_{split}.npy', mmap_mode='r', allow_pickle=False)
    subset = [('split','=',split)]
    meta = pd.read_parquet(data/'cohort.parquet', columns=META+['target_2025'], filters=subset)
    assignments = pd.read_parquet(data/'split_assignments.parquet',columns=['id','split','dateOfLoss'],filters=subset)
    return checked_part(X, y, ids, meta, assignments, split, SPLITS[split])


def load_development(root):
    dev = {split: read_partition(root,split) for split in ('train','validation')}
    if np.intersect1d(dev['train']['id'], dev['validation']['id']).size:
        raise ValueError('Development splits share claim IDs')
    return dev


def training_design(train):
    X = train['X']
    constant = np.flatnonzero(np.ptp(X, axis=0)==0).tolist()
    if constant:
        raise ValueError(f'Intercept or other constant columns found in the classical matrix: {constant}')
    n, width = X.shape
    gram = np.empty((width+1,width+1), dtype=np.float64)
    gram[0,0] = n
    gram[0,1:] = gram[1:,0] = X.sum(axis=0)
    gram[1:,1:] = X.T @ X
    ev = np.linalg.eigvalsh(gram)
    tol = np.finfo(np.float64).eps * n * ev[-1]
    return {'training_rows':n, 'classical_columns':width, 'columns_with_intercept':width+1,
            'rank_with_intercept':int((ev>tol).sum()),
            'condition_number_with_intercept':float(np.sqrt(ev[-1]/ev[0])) if ev[0]>tol else None,
            'gram_eigenvalue_tolerance':float(tol), 'constant_input_columns':constant,
            'method':'Square root of the spectral condition number of the float64 training Gram matrix including intercept.'}
