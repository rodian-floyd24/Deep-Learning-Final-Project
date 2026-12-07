"""Summarize the chosen network on training-defined severity bands and validation loss years."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare(run):
    project=Path(__file__).resolve().parents[2]
    thresholds=json.loads((project/'section3/runs/benchmark_01/results/tail_thresholds.json').read_text())
    results=json.loads((run/'results.json').read_text())
    table=pd.read_parquet(run/'validation_paired.parquet')
    if len(table)!=7805 or not table.id.is_unique or set(table.loss_year)!={2019,2020}:
        raise ValueError('Invalid validation cohort')
    y=table.observed.to_numpy()
    pred=table.residual_nn.to_numpy()
    gamma=table.Gamma.to_numpy()
    if not (np.isfinite(pred).all() and (pred>0).all() and (pred/gamma>=.5-1e-6).all() and (pred/gamma<=2+1e-6).all()):
        raise ValueError('Invalid positive or bounded correction')
    np.testing.assert_allclose(np.sqrt(np.square(y-pred).mean()), results['selected_seed42']['rmse'], atol=1e-7,rtol=0)
    groups={'all':np.ones(len(y),dtype=bool),'2019':table.loss_year.eq(2019).to_numpy(),'2020':table.loss_year.eq(2020).to_numpy(),
            'below_p90':y<thresholds['p90'],'p90_to_below_p99':(y>=thresholds['p90'])&(y<thresholds['p99']),
            'p99_and_above':y>=thresholds['p99']}
    rows=[]
    for label,group in groups.items():
        ea=gamma[group]-y[group]
        en=pred[group]-y[group]
        rows.append(dict(group=label,n=int(group.sum()),gamma_rmse=np.sqrt(np.mean(ea**2)),network_rmse=np.sqrt(np.mean(en**2)),
                         gamma_minus_network_sse=np.sum(ea**2-en**2),gamma_mae=np.mean(np.abs(ea)),network_mae=np.mean(np.abs(en)),
                         gamma_signed_total_error=ea.sum(),network_signed_total_error=en.sum(),
                         gamma_underpredicted=int((ea<0).sum()),network_underpredicted=int((en<0).sum())))
    scales=pd.DataFrame(rows).set_index('group')
    for partition in [('2019','2020'),('below_p90','p90_to_below_p99','p99_and_above')]:
        for col in ['n','gamma_minus_network_sse','gamma_signed_total_error','network_signed_total_error']:
            np.testing.assert_allclose(scales.loc[list(partition),col].sum(),scales.at['all',col],atol=.002,rtol=1e-11)
    scales.to_csv(run/'validation_groups.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    compare(parser.parse_args().run)
