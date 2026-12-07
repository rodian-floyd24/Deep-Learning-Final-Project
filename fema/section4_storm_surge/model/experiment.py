"""Fit and issue a prespecified intake-time surge trigger; the prediction command never reads held-out outcomes."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
INPUTS = HERE.parent / 'inputs'
PILOT = PROJECT / 'section4_storm_modalities'
PRIOR = PILOT / 'models/run_01/model_freeze.json'
LATER = PROJECT / 'section4_storm_gap/fresh'
FROZEN = HERE / 'freeze.json'
DESIGN = HERE / 'design.json'
COLUMNS = ['id', 'storm', 'split', 'baseline', 'surge_ft']
BLENDS = (0., .25, .5, .75, 1.)
THRESHOLD = 6.
CAP = 2.


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows(kind):
    path = INPUTS / ('development.parquet' if kind == 'development' else kind + '_features.parquet')
    names = set(pq.ParquetFile(path).schema_arrow.names)
    columns = list(COLUMNS)
    if kind == 'development':
        columns.append('observed')
    else:
        blocked = {key for key in names if key.casefold() in {'observed', 'y', 'paid', 'target', 'amountpaidonbuildingclaim'}}
        require(not blocked, 'Held-out predictor file contains a payment target')
    require(set(columns) <= names, f'{path.name} lacks required columns')
    df = pd.read_parquet(path, columns=columns)
    require(df.id.is_unique and df.id.notna().all() and len(df) > 0, 'Invalid claim IDs')
    require(np.isfinite(df.baseline).all() and df.baseline.gt(0).all(), 'Invalid baseline')
    known = df.surge_ft.dropna()
    require(np.isfinite(known).all() and known.ge(0).all(), 'Invalid surge upper bound')
    if kind == 'development':
        require(np.isfinite(df.observed).all() and df.observed.gt(0).all(), 'Invalid development payments')
    return df, path


def confirm_membership(df, kind):
    if kind == 'later':
        path = LATER / 'features_2026.parquet'
        record = read(LATER / 'feature_receipt.json')
        require(digest(path) == record['features_sha256'], 'Prior 2026 features changed')
        original = pd.read_parquet(path, columns=['id', 'baseline']).set_index('id', verify_integrity=True)
        require(len(df.storm.unique()) == 1 and df.storm.iloc[0] == 'AL092026', 'Wrong prospective storm')
    else:
        folder = PILOT / 'inputs'
        path = folder / ('development.npz' if kind == 'development' else 'test_features.npz')
        manifest = read(folder / 'receipt.json')
        require(digest(path) == manifest['sha256']['inputs/' + path.name], 'Prior pilot input changed')
        with np.load(path, allow_pickle=False) as data:
            require(('y' in data.files) == (kind == 'development'), 'Unexpected prior input schema')
            original = pd.DataFrame({k: data[k] for k in ('id', 'storm', 'split', 'baseline')})
            if kind == 'development':
                original['observed'] = data['y']
            original = original.set_index('id', verify_integrity=True)
    require(set(df.id) == set(original.index), 'Cohort IDs differ from frozen reference')
    aligned = original.loc[df.id]
    for k in aligned.columns:
        np.testing.assert_array_equal(df[k].to_numpy(), aligned[k].to_numpy())
    return path


def triggers(df):
    return df.surge_ft.ge(THRESHOLD).fillna(False).to_numpy(dtype=bool)


def fit_full(training):
    gate = triggers(training)
    b = training.baseline.to_numpy(dtype=float)
    y = training.observed.to_numpy(dtype=float)
    counts = training.groupby('storm').id.transform('size').to_numpy(dtype=float)
    weights = 1 / counts[gate]
    xy = np.sum(weights * b[gate] * y[gate])
    xx = np.sum(weights * np.square(b[gate]))
    raw = float(xy/xx) if xx > 0 else None
    multiplier = float(np.clip(raw, 1., CAP)) if raw is not None else 1.
    return raw, multiplier


def matched_budget(baseline, gate, multiplier):
    return float(1 + (multiplier - 1) * np.sum(baseline[gate]) / np.sum(baseline))


def apply(df, state):
    b = df.baseline.to_numpy(dtype=float)
    g = triggers(df)
    multiplier = state['full_multiplier']
    weight = state['selected_weight']
    out = df[['id', 'storm', 'baseline', 'surge_ft']].copy()
    out['triggered'] = g
    out['selected'] = b * (1 + weight*(multiplier-1)*g)
    out['full'] = b * (1 + (multiplier-1)*g)
    out['fixed25'] = b * (1 + .25*g)
    out['uniform_training'] = b * state['uniform_training_multiplier']
    out['uniform_equal_budget'] = b * matched_budget(b, g, multiplier)
    out['scalar'] = b * state['previous_scalar']
    np.testing.assert_allclose(out.full.sum(), out.uniform_equal_budget.sum(), rtol=3.e-15, atol=1.e-5)
    return out


def metrics(df, pred):
    y = df.observed.to_numpy(dtype=float)
    sq = np.square(pred - y)
    within = pd.Series(sq).groupby(df.storm.to_numpy()).mean()
    signed = np.sum(y - pred)
    return {'observed': float(y.sum()), 'predicted': float(pred.sum()), 'signed_gap': float(signed),
            'absolute_gap': float(abs(signed)), 'claim_rmse': float(np.sqrt(np.mean(sq))),
            'storm_rmse': float(np.sqrt(within.mean()))}


def support(df):
    bits = pd.DataFrame({'storm': df.storm, 'known': df.surge_ft.notna(),
                         'triggered': triggers(df), 'baseline': df.baseline})
    bits['triggered_baseline'] = bits.baseline * bits.triggered
    return bits.groupby('storm', as_index=False).agg(claims=('baseline','size'), known=('known','sum'),
                                                     triggered=('triggered','sum'), baseline=('baseline','sum'),
                                                     triggered_baseline=('triggered_baseline','sum'))


def artifact_hashes(paths):
    return {str(p.relative_to(PROJECT)): digest(p) for p in paths}


def fit():
    require(not FROZEN.exists(), 'A frozen run already exists')
    df, source = load_rows('development')
    prior_file = confirm_membership(df, 'development')
    train = df[df.split.eq('train')]
    val = df[df.split.eq('validation')]
    require(len(train) == 21362 and len(val) == 5980 and len(train)+len(val) == len(df), 'Unexpected development size')
    require(set(train.storm).isdisjoint(val.storm) and set(val.storm) == {'AL192020','AL292020'}, 'Unexpected storms')
    raw, multiplier = fit_full(train)
    state = {'threshold_ft': THRESHOLD, 'full_multiplier': multiplier, 'raw_multiplier': raw,
             'uniform_training_multiplier': matched_budget(train.baseline.to_numpy(), triggers(train), multiplier),
             'previous_scalar': read(PRIOR)['scalar'], 'fit_storms': sorted(train.storm.unique()),
             'validation_storms': sorted(val.storm.unique()), 'selected_weight': 0.}
    rows = []
    g = triggers(val)
    b = val.baseline.to_numpy()
    for w in BLENDS:
        rows.append(dict(weight=w, **metrics(val,b*(1 + w*(multiplier-1)*g))))
    base = rows[0]
    for row in rows:
        row['feasible'] = bool(row['claim_rmse'] <= base['claim_rmse'] and row['storm_rmse'] <= base['storm_rmse'])
    chosen = min((r for r in rows if r['feasible']), key=lambda r: (r['absolute_gap'],r['weight']))
    state['selected_weight'] = chosen['weight']
    files = []
    for name, record in [('training', train), ('validation', val)]:
        out = apply(record, state)
        out['observed'] = record.observed
        path = HERE/(name + '_forecasts.parquet')
        out.to_parquet(path, index=False)
        sup = HERE/(name + '_support.csv')
        support(record).to_csv(sup, index=False)
        files.extend([path, sup])
    grid = HERE/'validation_grid.csv'
    pd.DataFrame(rows).to_csv(grid, index=False)
    files.append(grid)
    state.update(frozen_utc=utc(), fit_claims=len(train), validation_claims=len(val), heldout_payments_opened=False,
                 locked_files_sha256=artifact_hashes([source, prior_file, PRIOR, Path(__file__), DESIGN,
                    HERE.parent/'protocol.json',INPUTS/'receipt.json',*files]))
    write_json(FROZEN, state)
    print('Training triggers', int(triggers(train).sum()), 'validation triggers', int(g.sum()),
          'full multiplier', multiplier, 'validation-selected weight', chosen['weight'], flush=True)


def verify_freeze():
    state = read(FROZEN)
    for filename, expected in state['locked_files_sha256'].items():
        require(digest(PROJECT/filename) == expected, 'Changed frozen dependency: '+filename)
    return state


def issue(kind):
    require(kind in ('test','later'), 'Invalid feature-only partition')
    receipt = HERE/(kind + '_forecast_receipt.json')
    require(not receipt.exists(), 'Forecasts already issued for '+kind)
    state = verify_freeze()
    df, source = load_rows(kind)
    prior_path = confirm_membership(df, kind)
    require(set(df.storm).isdisjoint(state['fit_storms'] + state['validation_storms']), 'Cross-partition storm overlap')
    out = apply(df, state)
    path = HERE/(kind + '_forecasts.parquet')
    out.to_parquet(path, index=False)
    check = pd.read_parquet(path)
    require(check.equals(out), 'Forecast serialization changed data')
    sup = HERE/(kind + '_support.csv')
    support(df).to_csv(sup, index=False)
    write_json(receipt, dict(issued_utc=utc(), feature_only=True, freeze_sha256=digest(FROZEN),
        inputs_sha256=artifact_hashes([source, prior_path]), forecasts_sha256=digest(path), support_sha256=digest(sup),
        storms=sorted(df.storm.unique()), n_claims=len(df), triggered=int(out.triggered.sum()), columns=list(out)))
    print(kind,'published',len(df),'forecasts,',int(out.triggered.sum()),'triggered',flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['fit','test','later'])
    args = parser.parse_args()
    if args.action == 'fit':
        fit()
    else:
        issue(args.action)
