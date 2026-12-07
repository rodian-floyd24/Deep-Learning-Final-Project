"""Check the deliverables against the frozen inputs and independently sum the saved claim errors."""
import base64
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
import nbformat
import numpy as np
import pandas as pd
from PIL import Image

from section3.release_contract import sha, write_json
from section4.final_evaluation import verify_output


def read(path):
    return json.loads(path.read_text())


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-5)


def check_period(run, split, pair_path):
    pair = pd.read_parquet(pair_path)
    results = run/'results'
    def load(name):
        df = pd.read_csv(results/(name+'.csv'), float_precision='round_trip')
        return df[df.split.eq(split)]
    summary = load(split+'_comparison').set_index('model')
    bands = load('band_diagnostics')
    contributions = load('paired_band_contributions')
    cal = load('calibration')
    groups = load('subgroups')
    n = {'validation':7805,'test':46414}[split]
    years = {'validation':{2019,2020},'test':{2021,2022,2023}}[split]
    assert len(pair) == n and pair.id.is_unique and pair.split.eq(split).all() and set(pair.loss_year)==years
    cuts = read(run/'neural_freeze.json')['tail_thresholds']
    y = pair.observed.to_numpy(dtype=np.float64)
    assert np.isfinite(y).all() and (y>0).all()
    labels = np.select([y<cuts['p90'], y<cuts['p99']],['Below P90','P90 to below P99'],default='P99 and above')
    squared = {}
    for model in ('OLS','Gamma','MLP'):
        pred = pair[model].to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(pred,np.maximum(pair[model+'_raw'],0))
        err = pred-y
        squared[model] = np.square(err)
        expected = dict(n=n,rmse=np.sqrt(np.mean(err**2)),mae=np.abs(err).mean(),bias=err.mean(),r2=1-(err@err)/((y-y.mean())@(y-y.mean())),predicted_total=pred.sum(),observed_total=y.sum(),aggregate_ratio=pred.sum()/y.sum())
        for metric, value in expected.items():
            close(summary.loc[model,metric],value)
        by_band = bands[bands.model.eq(model)].set_index('band')
        for label in np.unique(labels):
            keep = labels==label
            row = by_band.loc[label]
            assert row['n'] == keep.sum() and row.underpredicted_n == (err[keep]<0).sum()
            close(row.sse_share, squared[model][keep].sum()/squared[model].sum())
            close(row.signed_total_error, err[keep].sum())
            close(row.predicted_total,pred[keep].sum()); close(row.observed_total,y[keep].sum())
        for row in cal[cal.model.eq(model)].itertuples():
            keep = (pred>=row.lower_inclusive) & (pred<row.upper_exclusive)
            assert row.n == keep.sum()
            if row.n:
                close(row.observed_mean,y[keep].mean()); close(row.predicted_mean,pred[keep].mean())
        for field in ['loss_year','occupancy_group']:
            levels = pair[field].astype('string').fillna('Missing').replace('','Missing')
            subset = groups[groups.model.eq(model) & groups.field.eq(field)]
            assert subset.n.sum() == n
            for row in subset.itertuples():
                keep = np.asarray(levels.eq(str(row.group)),dtype=bool)
                assert row.n==keep.sum() and bool(row.sparse)==(row.n<30)
                close(row.rmse, np.sqrt(squared[model][keep].mean()))
    for row in contributions.itertuples():
        keep=labels==row.band
        close(row.gamma_minus_mlp_sse, (squared['Gamma'][keep]-squared['MLP'][keep]).sum())
    for baseline in ('Gamma','OLS'):
        diff = summary.at[baseline,'rmse']-summary.at['MLP','rmse']
        close(summary.at['MLP','mlp_improvement_vs_'+baseline.lower()+'_pct'],100*diff/summary.at[baseline,'rmse'])
    return pair.id


def audit(run, benchmark):
    freeze = read(run/'neural_freeze.json')
    receipt = verify_output(run/'final')
    state = read(benchmark/'final_test_state.json')
    assert state['status']=='complete' and receipt['binding']==state['binding']
    for file, digest in read(benchmark/'verification/run_files_sha256.json').items():
        assert sha(benchmark/file)==digest, file
    for file, digest in freeze['development_file_sha256'].items():
        assert sha(run/file)==digest, file
    for file, digest in freeze['scoring_code_sha256'].items():
        assert sha(Path(__file__).resolve().parents[1]/file)==digest, file
    inference=read(run/'test_inference.json')
    assert inference['neural_freeze_sha256']==sha(run/'neural_freeze.json') and receipt['binding']['test_inference_report_sha256']==sha(run/'test_inference.json')
    for name, digest in inference['input_file_sha256'].items():
        assert sha(Path(inference['release_root'])/name)==digest, name
    assert sha(run/'winner.pt')==freeze['model_sha256'] and sha(benchmark/'benchmark_freeze.json')==freeze['benchmark_freeze_sha256']
    val_ids = check_period(run,'validation',run/'validation_paired.parquet')
    test_ids = check_period(run,'test',run/'final/paired_test.parquet')
    assert not np.intersect1d(val_ids,test_ids).size
    prefix=run/'section_4_neural_model'
    nb = nbformat.read(prefix.with_suffix('.ipynb'),as_version=4)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == 'code']
    assert code and all(c.execution_count is not None for c in code)
    assert not any(o.output_type=='error' for c in code for o in c.outputs)
    assert any(c.outputs for c in code)
    soup = BeautifulSoup(prefix.with_suffix('.html').read_text(),'html.parser')
    assert prefix.with_suffix('.md').stat().st_size>0
    figures = sorted((run/'figures').glob('*.png'))
    assert len(figures)==4
    for p in figures:
        with Image.open(p) as img:
            img.verify()
    embedded = [base64.b64decode(i['src'].split(',',1)[1]) for i in soup.select('img[src^="data:image/png"]')]
    assert sorted(embedded)==sorted(p.read_bytes() for p in figures)
    for link in soup.select('a[href]'):
        uri=urlsplit(link['href'])
        if not uri.scheme and uri.path:
            assert (run/unquote(uri.path)).exists(),link['href']
    report={'status':'PASS','prefreeze_tests': [s for s in (run/'verification/prefreeze_tests.txt').read_text().splitlines() if s.startswith('Ran ')], 'frozen_development_and_source_hashes_verified':True,'original_section3_artifact_hashes_verified':True,'joint_evaluation_receipt_verified':True,'claim_level_metrics_tail_contributions_calibration_and_subgroups_recomputed':True,'validation_records':len(val_ids),'test_records':len(test_ids),'verified_figures':len(figures),'executed_notebook_cells':len(code),'html_tables':len(soup.select('table')),'html_local_links_resolved':True}
    products = [prefix.with_suffix(end) for end in ['.md','.html','.ipynb']] + figures + sorted((run/'results').glob('*.csv')) + [run/name for name in ['neural_freeze.json','final/paired_test.parquet','final/comparison_receipt.json','final/final_scores.csv']]
    report['artifact_sha256']={str(path.relative_to(run)):sha(path) for path in products}
    write_json(run/'verification/delivery_audit.json',report)
