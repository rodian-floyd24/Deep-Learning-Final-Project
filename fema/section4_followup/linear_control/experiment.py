"""Conventional comparator for the policy feature experiment on NFIP severity."""
import argparse
import json
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from section4_followup.policy_features.experiment import CONDO_CODES, data


def preprocessing(train, validation):
    medians = np.nanmedian(train[:, :3], axis=0)
    for matrix in (train, validation):
        first = matrix[:, :3]
        first[:] = np.where(np.isfinite(first), first, medians)
    centers = train[:, :3].mean(axis=0)
    scales = train[:, :3].std(axis=0)
    if not np.all(scales > 0):
        raise ValueError('Degenerate training normalization')
    for matrix in (train, validation):
        matrix[:, :3] = (matrix[:, :3] - centers) / scales
        if not np.isfinite(matrix).all():
            raise ValueError('Nonfinite input')
    stats = {'medians': medians.tolist(), 'centers': centers.tolist(), 'scales': scales.tolist()}
    neural_stats = json.loads((HERE.parent / 'policy_features' / 'run_01' / 'preprocessing.json').read_text())
    for key, values in stats.items():
        np.testing.assert_array_equal(values, neural_stats[key])
    return stats


def fit(design, ratio):
    log_ratio = np.log(ratio)
    ridge = 0.02

    def objective(beta):
        correction = design @ beta
        ratio_to_mean = ratio * np.exp(-correction)
        value = (ratio_to_mean - log_ratio + correction - 1).mean() + ridge * (correction ** 2).mean()
        gradient = design.T @ (1 - ratio_to_mean + 2 * ridge * correction) / len(ratio)
        return value, gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 1000, 'maxls': 50, 'gtol': 1e-9, 'ftol': 1e-14})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(result.message)
    grad_max = float(np.max(np.abs(result.jac)))
    if grad_max > 2e-6:
        raise ValueError(f'Insufficient stationarity: max absolute gradient {grad_max}')
    return result.x, {'success': bool(result.success), 'reason': str(result.message),
                      'iterations': int(result.nit), 'objective': float(result.fun),
                      'gradient_max_abs': grad_max}


def main(out):
    out.mkdir(exist_ok=False)
    training, gamma, y, _, _ = data('train')
    valid, gamma_valid, y_valid, ids, _ = data('validation')
    stats = preprocessing(training, valid)
    columns = np.array(['log_gamma', 'log1p_coverage', 'log_policy_count', 'unavailable_policy_count',
                        *['condo_' + c for c in CONDO_CODES[1:]], 'condo_unknown'])
    rows = []
    models = {}
    paired = pd.DataFrame({'id': ids})
    for arm, width in [('control', 2), ('policy', len(columns))]:
        active = np.flatnonzero(np.ptp(training[:, :width], axis=0) > 0)
        X = np.column_stack((np.ones(len(y)), training[:, active]))
        X_valid = np.column_stack((np.ones(len(ids)), valid[:, active]))
        coef, convergence = fit(X, y / gamma)
        pred = gamma_valid * np.exp(X_valid @ coef)
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise ValueError('Invalid predicted mean')
        paired[arm] = pred
        error = pred - y_valid
        row = {'arm': arm, 'n': len(ids), 'parameter_count': len(coef),
               'rmse': np.sqrt(np.mean(error ** 2)), 'mae': np.mean(np.abs(error)),
               'aggregate_ratio': pred.sum() / y_valid.sum(), 'bias': error.mean(),
               'r2': 1 - (error ** 2).sum() / ((y_valid - y_valid.mean()) ** 2).sum()}
        rows.append(row)
        models[arm] = {'features': ['intercept', *columns[active]], 'coef': coef.tolist(), **convergence}
        print(row, convergence, flush=True)
    (out/'fits.json').write_text(json.dumps({'preprocessing': stats, 'fits': models}, indent=2) + '\n')
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    paired.to_parquet(out/'validation_paired.parquet', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'run_01')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out)
