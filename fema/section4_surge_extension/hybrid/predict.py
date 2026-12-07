"""Apply the original FL no-rain hybrid to raw intake fields, preserving physical county for forecast lookup."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from section4_rainfall.claims.prepare import RELEASE, digest, save, normalize
from section4_large_claims.models import experiment as frozen

PREDICTORS = ['id', 'state', 'dateOfLoss', 'countyCode', 'occupancyType', 'totalBuildingInsuranceCoverage',
              'originalConstructionDate', 'ratedFloodZone', 'numberOfFloorsInTheInsuredBuilding',
              'elevatedBuildingIndicator', 'basementEnclosureCrawlspaceType', 'postFIRMConstructionIndicator']
ENCODER = RELEASE / 'artifacts/neural_preprocessor.joblib'
CPI = ROOT / 'data/raw/cpi_annual.csv'


def predict(raw):
    design = frozen.verify_original()
    ckpt = frozen.load_baseline()
    expected = dict((name, sha) for sha, name in (line.split(maxsplit=1) for line in
                        (RELEASE / 'SHA256SUMS').read_text().splitlines()))
    assert digest(ENCODER) == expected[str(ENCODER.relative_to(RELEASE))]
    proc = joblib.load(ENCODER)
    d = raw[PREDICTORS].reset_index(drop=True).copy()
    ids = pd.to_numeric(d.id, errors='raise').to_numpy(np.int64)
    assert len(d) > 0 and pd.Index(ids).is_unique
    loss = normalize(d.dateOfLoss)
    age = (loss-normalize(d.originalConstructionDate)).dt.days / 365.2425
    d['building_age'] = age.where(age.between(0, 200))
    assert loss.notna().all()
    coverage = pd.to_numeric(d.totalBuildingInsuranceCoverage, errors='coerce')
    coverage = coverage.where(np.isfinite(coverage) & coverage.ge(0))
    cpi = pd.read_csv(CPI).set_index('year').cpi
    # This interim scaled column is replaced with log nominal coverage by the archived model.
    d['coverage_2025'] = coverage.astype(float)
    known_year = loss.dt.year.isin(cpi.index)
    d.loc[known_year, 'coverage_2025'] = coverage[known_year] * (cpi.loc[2025] / loss[known_year].dt.year.map(cpi))
    physical = d.countyCode.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    fl_counties = set(pd.read_csv(ROOT/'data/raw/florida_counties.csv', dtype=str).countyCode)
    d['countyCode'] = physical.mask(physical.notna() & ~physical.isin(fl_counties), '__UNKNOWN_DOCUMENTATION__')
    encoded = np.ascontiguousarray(proc.transform(d), dtype=np.float32)
    classical = np.ascontiguousarray(encoded[:,proc.classical_indices], dtype=np.float64)
    assert encoded.shape == (len(d),115) and classical.shape == (len(d),108)
    outside = d.state.ne('FL').to_numpy()
    if outside.any():
        present = physical[outside].dropna()
        assert present.str.fullmatch(r'[0-9]{5}').all() and not present.str.startswith('12').any()
        cols = [i for i,key in enumerate(proc.feature_names) if key.startswith('countyCode_')]
        cols_c = [i for i,key in enumerate(proc.classical_names) if key.startswith('countyCode_')]
        assert cols and cols_c
    part = dict(ids=ids, meta=pd.DataFrame({'coverage_nominal':coverage}), X=encoded, classical=classical)
    gamma, hybrid = frozen.predict_baseline(part, design, ckpt)
    if outside.any():
        # Missing stayed distinct in the original encoder. The common-training support
        # transform applied by predict_baseline subsequently pins its missing indicator to zero.
        assert not part['X'][outside][:,cols].any() and not part['classical'][outside][:,cols_c].any()
    return pd.DataFrame({'id':ids, 'gamma':gamma, 'baseline':hybrid}), {
        'model_freeze_sha256':frozen.OLD_FREEZE, 'encoder_sha256':digest(ENCODER), 'script_sha256':digest(Path(__file__)),
        'raw_feature_names':PREDICTORS, 'input_rows':len(d), 'external_missing_counties':int(physical[outside].isna().sum()),
        'external_rows_with_zero_neural_and_classical_county_blocks':int(outside.sum()),
        'external_county_handling':'Physical county kept for surge matching. Frozen neural county block is zero. The classical county term equals its Miami-Dade reference contribution.',
        'nominal_coverage_at_intake':True, 'no_refit':True}


def replay():
    reference = pd.read_parquet(ROOT/'section4_storm_modalities/claims/test_forecasts.parquet',
                                columns=['id','baseline','gamma']).set_index('id')
    original = pd.read_parquet(ROOT/'data/raw/claims.parquet', columns=PREDICTORS)
    # Read only predictors from 2021–23 claims with archival paired forecasts. Sample on ID without outcomes.
    aligned = original[original.id.isin(reference.index)].sort_values('id').iloc[::17].reset_index(drop=True)
    assert len(aligned)>1000
    preds, info = predict(aligned)
    target = reference.loc[preds.id]
    errors = {}
    for col in ['baseline','gamma']:
        diff = np.abs(preds[col].to_numpy()-target[col].to_numpy())
        errors[col] = float(diff.max())
        np.testing.assert_allclose(preds[col],target[col],atol=.01,rtol=1e-8)
    external = aligned.head(3).copy()
    external['state'] = 'TX'
    external['countyCode'] = ['48001','48003',None]
    _, other = predict(external)
    info.update(status='PASS', reference_file_sha256=digest(ROOT/'section4_storm_modalities/claims/test_forecasts.parquet'),
                rows_replayed=len(preds),max_abs_dollars=errors,
                synthetic_county_fallback_check=other['external_rows_with_zero_neural_and_classical_county_blocks']==3)
    save(HERE/'replay.json',info)


def main():
    parser=ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'external_baseline.parquet')
    args=parser.parse_args()
    if not args.replay and args.input is None:
        parser.error('Provide --replay or --input')
    if args.replay:
        replay()
    if args.input is not None:
        features=pd.read_parquet(args.input,columns=PREDICTORS)
        predictions, receipt=predict(features)
        train_ids=np.load(frozen.OLD/'common_train_ids.npy',allow_pickle=False)
        val_ids=np.load(frozen.OLD/'common_validation_ids.npy',allow_pickle=False)
        prior_surge=ROOT/'section4_storm_surge/inputs'
        compared={'hybrid_training':train_ids,'hybrid_validation':val_ids}
        for name in ['development','test_features','later_features']:
            compared['surge_'+name]=pd.read_parquet(prior_surge/(name+'.parquet'),columns=['id']).id
        for name, ids in compared.items():
            if predictions.id.isin(ids).any():raise ValueError('Claim ID overlap with '+name)
        receipt['prior_compared_id_counts']={name:len(ids) for name,ids in compared.items()}
        predictions.to_parquet(args.output,index=False)
        receipt.update(input_sha256=digest(args.input),output_sha256=digest(args.output),
                       outcome_columns_read=False,observed_id_overlap=0)
        save(args.output.with_suffix('.json'),receipt)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        main()
