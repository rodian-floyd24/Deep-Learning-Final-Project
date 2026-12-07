"""Evaluate predeclared shrinkage weights using the saved validation forecasts."""
import json
from pathlib import Path
import os

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/'run_01'


def blend(gamma, fitted, index):
    if index == 0:
        return gamma
    if index == 20:
        return fitted
    return gamma * np.exp((index / 20.) * np.log(fitted / gamma))


def main():
    plan = json.loads((RUN/'shrinkage_design.json').read_text())
    if '0.05' not in plan['grid']:
        raise ValueError('Expected fixed shrinkage grid')
    official = pd.read_parquet(HERE.parents[1]/'section4/runs/neural_01/validation_paired.parquet',columns=['id','observed','Gamma'])
    linear = pd.read_parquet(RUN/'validation_paired.parquet')
    if len(linear) != 7805 or not np.array_equal(linear.id, official.id) or not linear.id.is_unique:
        raise ValueError('Invalid validation pairing')
    gamma = official.Gamma.to_numpy()
    y = official.observed.to_numpy()
    metrics = []
    forecasts = pd.DataFrame({'id':linear.id})
    for arm in ['control','policy']:
        preds = linear[arm].to_numpy()
        options = []
        for index in range(21):
            p = blend(gamma,preds,index)
            err = p-y
            options.append({'arm':arm,'index':index,'weight':index/20.,'rmse':float(np.sqrt(np.mean(err**2))),
                            'mae':float(np.mean(np.abs(err))),'bias':float(np.mean(err)),
                            'aggregate_ratio':float(p.sum()/y.sum())})
        winner = min(options,key=lambda entry:(entry['rmse'],entry['index']))
        for row in options:
            row['selected'] = row['index']==winner['index']
        metrics.extend(options)
        forecasts[arm] = blend(gamma,preds,winner['index'])
        print(winner,flush=True)
    pd.DataFrame(metrics).to_csv(RUN/'shrinkage_metrics.csv',index=False)
    forecasts.to_parquet(RUN/'validation_shrinkage.parquet',index=False)


if __name__ == '__main__':
    main()
