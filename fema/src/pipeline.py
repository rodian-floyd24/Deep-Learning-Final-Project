"""Rebuild Section 1 from the verified frozen snapshot. Never trains prediction models."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
from .acquire import verify_cached
from .cohort import build_cohort
from .preprocess import run_preprocessing
ROOT=Path(__file__).resolve().parents[1]


def run(root=ROOT):
    root=Path(root)
    for name in ['data/processed','artifacts','tables','figures','reports']:
        (root/name).mkdir(parents=True,exist_ok=True)
    manifest=verify_cached(root)
    cfg=json.loads((root/'config.json').read_text())
    raw=pd.read_parquet(root/'data/raw/claims.parquet')
    cpi=pd.read_csv(root/'data/raw/cpi_annual.csv')
    dictionary=json.loads((root/'provenance/dictionary.json').read_text())
    cohort,universe,cs=build_cohort(raw,cpi,root,cfg,event_field=['eventDesignationNumber','ficoNumber'])
    universe.to_parquet(root/'data/processed/audited_universe.parquet',index=False)
    pre,pm=run_preprocessing(cohort,root,cfg,dictionary)
    from .eda import run_eda
    es=run_eda(universe,cohort,root,source_complete=manifest['snapshot_stable'] and manifest['records']==len(raw))
    from .verify import verify_outputs
    checks=verify_outputs(root,cohort,pre)
    from .report import write_reports
    write_reports(root,cs,pm,es,checks)
    return cs,pm,es,checks

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached',action='store_true',help='Explicitly document use of verified frozen data (default)')
    parser.parse_args(); out=run(); print(json.dumps({'cohort':out[0],'shapes':out[1]['shapes'],'verification':out[3]},indent=2,default=str))
