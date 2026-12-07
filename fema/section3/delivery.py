"""Freeze the successful estimators and verify actual delivery files independently."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlparse

import joblib
import numpy as np
import pandas as pd
from section3.release_contract import sha, write_json, release_hashes


def freeze_models(root, out, spec, winners):
    eligible = [w for w in winners if w['status']=='eligible']
    if not eligible:
        raise ValueError('Every benchmark failed; no model can be frozen. Inspect results/candidate_results.json.')
    best = min(eligible, key=lambda w:(w['validation_rmse'],w['candidate_id']))
    chosen = {w['family']:w['candidate_id'] for w in eligible}
    available = {w['family']:{'path':w['model_path'],'sha256':sha(out/w['model_path']),
                             'size_bytes':(out/w['model_path']).stat().st_size,
                             'fit_seconds':w['fit_seconds'],'parameters':w['parameters']} for w in eligible}
    write_json(out/'benchmark_freeze.json', {
        'frozen_utc':datetime.now(timezone.utc).isoformat(), 'release_sha256':spec['release_sha256'],
        'config_sha256':sha(out/'benchmark_config.json'),'section2_sha256':spec['section2_sha256'],
        'schema_hashes':spec['schema_hashes'], 'ordered_classical_features':spec['feature_names'],
        'ordered_neural_features':json.loads((root/'artifacts/preprocessing_manifest.json').read_text())['feature_names'],
        'family_winners':chosen,'models':available,'overall_candidate_id':best['candidate_id'],
        'overall_family':best['family'],'named_baseline_candidate_id':'B1-ols',
        'unavailable_families':{w['family']:w.get('failure_reason') for w in winners if w['status']!='eligible'},
        'model_fit_partition':'train','selection_partition':'validation','refit_on_validation':False,
        'selection':spec['selection'],'metrics':spec['metrics'],'projection':spec['projection'],
        'bias_convention':spec['bias_convention'],'target':spec['target'],'schema_widths':{'classical':108,'neural':115},
        'predictions_sha256':{s:sha(out/f'predictions/{s}.parquet') for s in ['train','validation']},
        'test_evaluated':False,'test_status':'Reserved for a single comparison after neural and conventional procedures are frozen.'})


def validate_models(root, out, dev, spec, source_hashes):
    freeze=json.loads((out/'benchmark_freeze.json').read_text())
    rows=json.loads((out/'results/candidate_results.json').read_text())
    pre=json.loads((out/'verification/prefit_commitment.json').read_text())
    assert pre['config_sha256']==sha(out/'benchmark_config.json')==freeze['config_sha256']
    assert [r['candidate_id'] for r in rows]==[c['candidate_id'] for c in spec['candidates']]
    ids_sha=hashlib.sha256(np.ascontiguousarray(dev['train']['id']).tobytes()).hexdigest()
    for c,r in zip(spec['candidates'],rows,strict=True):
        assert r['parameters']==c['parameters'] and r['attempts'] and r['status'] in ['eligible','ineligible']
        assert all(a['fit_rows']==len(dev['train']['id']) and a['fit_ids_int64_bytes_sha256']==ids_sha and a['fit_partition']=='train' for a in r['attempts'])
        if r['status']=='eligible': assert r['attempts'][-1]['status']=='completed'
        else: assert r['failure_reason']
        if r['family']=='B2': assert r['parameters']['alpha']==len(dev['train']['id'])*r['ridge_lambda']
    winners=freeze['family_winners']
    eligible=[r for r in rows if r['status']=='eligible']
    for fam,cid in winners.items():
        assert cid==min((r for r in eligible if r['family']==fam),key=lambda r:(r['validation_rmse'],r['candidate_id']))['candidate_id']
    assert freeze['overall_candidate_id']==min(eligible,key=lambda r:(r['validation_rmse'],r['candidate_id']))['candidate_id']
    tol={'rtol':1e-10,'atol':1e-6}
    evidence=[]
    for split,part in dev.items():
        predictions=pd.read_parquet(out/f'predictions/{split}.parquet')
        assert len(predictions)==len(part['y'])*len(winners) and set(predictions.family)==set(winners)
        for fam,cid in winners.items():
            block=predictions.loc[predictions.family.eq(fam)]
            assert block.split.eq(split).all() and block.candidate_id.eq(cid).all()
            assert np.array_equal(block.id,part['id']) and np.array_equal(block.observed,part['y'])
            f=freeze['models'][fam]; assert f['sha256']==sha(out/f['path'])
            model=joblib.load(out/f['path'])
            assert model.feature_names==spec['feature_names'] and model.candidate_id==cid
            raw=model.predict_raw(part['X']); projected=model.predict(part['X'])
            assert np.isfinite(raw).all() and np.allclose(raw,block.raw_prediction,**tol)
            assert np.allclose(projected,block.prediction,**tol)
            assert np.array_equal(np.maximum(block.raw_prediction,0),block.prediction)
            if fam=='B0': assert np.all(block.raw_prediction==dev['train']['y'].mean())
            if fam=='B3': assert (raw>0).all() and model.target_scale==dev['train']['y'].mean()
            y=part['y']; e=block.prediction.to_numpy()-y
            observed_metrics={'rmse':np.linalg.norm(e)/np.sqrt(len(e)),'mae':np.sum(np.abs(e))/len(e),
                              'r2':1-np.dot(e,e)/np.dot(y-y.mean(),y-y.mean()),
                              'bias':np.sum(e)/len(e),'aggregate_ratio':block.prediction.sum()/y.sum()}
            ledger=next(r for r in eligible if r['candidate_id']==cid)
            assert all(np.isclose(v,ledger[split+'_'+k],rtol=1e-11,atol=1e-8) for k,v in observed_metrics.items())
            evidence.append({'family':fam,'candidate_id':cid,'split':split,'n':len(y),
                             'max_raw_replay_difference_usd':float(np.max(np.abs(raw-block.raw_prediction))),
                             'max_projected_replay_difference_usd':float(np.max(np.abs(projected-block.prediction)))})
    assert source_hashes==release_hashes(root)
    assert freeze['test_evaluated'] is False
    write_json(out/'verification/model_checks.json',{
        'status':'PASS','predictions_and_independent_metric_replays':evidence,'tolerance':tol,
        'fit_id_digest':ids_sha,'training_fits_checked':sum(len(r['attempts']) for r in rows),
        'config_hash_preserved':True,'approved_grid_attempted':True,'selection_recomputed':True,
        'split_and_target_alignment_checked':True,'source_hashes_unchanged':True})


def finish(project,root,out,spec,source_hashes):
    from bs4 import BeautifulSoup
    from PIL import Image
    import nbformat
    checks=out/'verification'
    with (checks/'focused_tests.log').open('w') as log:
        p=subprocess.run([sys.executable,'-Bm','unittest','discover','-s','section3','-p','test_*.py','-v'],
                         cwd=project,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode: raise RuntimeError('Focused tests failed; see '+str(checks/'focused_tests.log'))
    doc=out/'section_3_benchmark_model.html'
    soup=BeautifulSoup(doc.read_text(),'html.parser')
    if len(soup.find_all('img'))<5 or not soup.select('table tbody tr'):
        raise ValueError('Rendered report lacks the required figures or results')
    for a in soup.find_all('a',href=True):
        u=urlparse(a['href'])
        if not u.scheme and u.path and not (doc.parent/unquote(u.path)).exists():
            raise ValueError(f'Broken report link: {u.path}')
    figures=sorted((out/'figures').glob('*.png'))
    assert len(figures)==len(soup.find_all('img'))==5
    for img,chart in zip(soup.find_all('img'),figures,strict=True):
        uri=img['src']
        if uri.startswith('data:image/'):
            import base64, io
            payload=base64.b64decode(uri.split(',',1)[1],validate=True)
            if payload!=chart.read_bytes(): raise ValueError(f'Stale rendered figure: {chart.name}')
            image=io.BytesIO(payload)
        else: image=doc.parent/unquote(uri)
        with Image.open(image) as f: f.verify()
    from section3.check_saved_diagnostics import verify_tables
    write_json(checks/'diagnostics_replay.json',verify_tables(root,out))
    margins=pd.read_csv(out/'results/validation_subgroups.csv',keep_default_na=False)
    tails=pd.read_csv(out/'results/tail_diagnostics.csv')
    bins=pd.read_csv(out/'results/calibration_bins.csv')
    assert margins.groupby(['family','group_field']).n.sum().eq(7805).all()
    assert tails[tails.scope.eq('exclusive')].groupby('family').n.sum().eq(7805).all()
    assert np.allclose(tails[tails.scope.eq('exclusive')].groupby('family').sse_share.sum(),1)
    assert bins.groupby('family').n.sum().eq(7805).all() and bins.groupby('family').train_n.sum().eq(98832).all()
    nb=nbformat.read(out/'section_3_benchmark_model.ipynb',as_version=4)
    nbformat.validate(nb)
    cells=[c for c in nb.cells if c.cell_type=='code']
    assert cells and all(c.execution_count is not None and all(o.output_type!='error' for o in c.outputs) for c in cells)
    import base64
    embedded=[hashlib.sha256(base64.b64decode(o['data']['image/png'])).hexdigest() for c in cells
              for o in c.outputs if 'image/png' in o.get('data',{})]
    if embedded != [sha(chart) for chart in figures]:
        raise ValueError('Notebook figures differ from the final diagnostic images')
    assert sha(out/'benchmark_config.json')==json.loads((out/'benchmark_freeze.json').read_text())['config_sha256']
    assert source_hashes==release_hashes(root) and sha(Path(spec['archive_path']))==spec['release_sha256']
    assert sha(Path(spec['receipt_path']))==spec['receipt_sha256'] and sha(Path(spec['section2_path']))==spec['section2_sha256']
    assert all(sha(project/'section3'/f)==h for f,h in spec['fitting_code_sha256'].items())
    logs=(checks/'focused_tests.log').read_text().splitlines()
    test_summary=next(s for s in logs if s.startswith('Ran ') and ' test' in s)
    write_json(checks/'delivery_checks.json',{'status':'PASS','focused_tests':test_summary,
               'notebook_executed_cells':len(cells),'figures_verified':len(soup.find_all('img')),
               'rendered_tables':len(soup.find_all('table')),'local_report_links_resolved':True,
               'report_and_notebook_images_match_current_figures':True,
               'calibration_subgroup_tail_reconciliation':'PASS','refit_on_validation':False,'test_evaluated':False,
               'source_and_prefit_hashes_preserved':True,'complete_utc':datetime.now(timezone.utc).isoformat()})
    write_json(checks/'implementation_sha256.json',{p.name:sha(p) for p in sorted((project/'section3').glob('*.py'))})
    index={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='run_files_sha256.json'}
    write_json(checks/'run_files_sha256.json',index)
