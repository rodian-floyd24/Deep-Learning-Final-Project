"""Cross-artifact audit of executed code, numeric evidence and source provenance."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,re,sys
import numpy as np
import pandas as pd
import nbformat

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
def load(path): return json.loads((root/path).read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def source_hash(nb):
    return hashlib.sha256(json.dumps([{'cell_type':cell.cell_type,'source':cell.source} for cell in nb.cells],sort_keys=True).encode()).hexdigest()
cs=load('tables/cohort_summary.json'); pm=load('artifacts/preprocessing_manifest.json'); es=load('tables/eda_summary.json')
execution=load('reports/notebook_execution.json'); tests=load('reports/test_results.json')
nb=nbformat.read(root/'notebooks/section_1.ipynb',as_version=4)
code=[cell for cell in nb.cells if cell.cell_type=='code']
assert execution['status']=='PASS' and execution['notebook_sha256']==sha(root/'notebooks/section_1.ipynb')
assert execution['notebook_source_sha256']==source_hash(nb)
assert execution['code_cells']==len(code) and all(cell.execution_count is not None for cell in code)
assert execution['execution_counts']==[cell.execution_count for cell in code]
assert not any(output.output_type=='error' for cell in code for output in cell.get('outputs',[]))
for path,checksum in execution['implementation_checksums'].items():
    assert (root/path).exists() and sha(root/path)==checksum,f'Executed implementation differs: {path}'
assert tests['status']=='PASS' and tests['tests_run']>0 and tests['failures']==tests['errors']==0
for path,checksum in tests['source_checksums'].items():
    assert sha(root/path)==checksum,f'Test results refer to an older implementation: {path}'
assert len(es['figures'])==len(es['captions']) and all((root/path).is_file() for path in es['figures'])
report=(root/'reports/section_1_report.md').read_text(); html=(root/'reports/section_1_report.html').read_text()
assert html.count('data:image/png;base64,')==len(es['figures'])
# Narrative and the executed notebook must describe the same completed outputs.
a=report.index('## (a)'); b=report.index('## (b)'); c=report.index('## (c)'); fig=report.index('### Figures and interpretation'); end=report.index('## Verification, limitations')
markdown_cells=[cell.source for cell in nb.cells if cell.cell_type=='markdown']
for section in [report[a:b],report[b:c],report[c:fig],report[end:]]:
    assert section in markdown_cells,'Notebook explanatory text is stale relative to report'
for caption in es['captions']:
    expected=f"### Figure {caption['figure']}. {caption['title']}\n\n**Observed:** {caption['visible']}\n\n**Prediction relevance:** {caption['prediction_relevance']}\n\n**Limitation:** {caption['limitation']}\n\n**Later modeling implication:** {caption['later_modeling_implication']}"
    assert expected in markdown_cells,f'Notebook caption mismatch: {caption["figure"]}'
    assert caption['visible'] in report
for count in [cs['downloaded'],cs['retained'],*cs['splits'].values()]: assert f'{count:,}' in report
assert f"{len(pm['feature_names'])} columns" in report
alignment=pd.read_csv(root/'course_alignment.csv'); evidence=set()
for entry in alignment['output evidence']:
    for raw in str(entry).split(';'):
        path=raw.strip().split('#')[0]
        if path and not path.startswith('http'): evidence.add(path)
assert all((root/path).exists() for path in evidence)
config=load('config.json'); dates=pd.date_range(f"{config['loss_year_start']}-01-01",f"{config['training_end']}-12-01",freq='MS')
monthly=pd.read_csv(root/'tables/monthly_panel.csv')
assert len(monthly)==len(dates) and monthly.published_claim_records.sum()==es['training_universe_n']
assert all(pm['shapes'][split]['X'][1]==len(pm['feature_names']) for split in pm['shapes'])
register=pd.read_csv(root/'tables/feature_register.csv')
assert register.field.is_unique and register.official_definition_or_derivation.notna().all() and register.unit.notna().all()
assert not register.official_definition_or_derivation.eq('Derived audit variable').any()
assert not register.unit.eq('unknown/not used').any()
assert set(register.loc[register.status.eq('include'),'field'])==set(pm['numeric_features']+pm['categorical_features'])
encoded=register.loc[register.status.eq('included output column')].sort_values('output_index')
assert encoded.field.tolist()==pm['feature_names']
assert encoded.included_classical_output.sum()==len(pm['classical_feature_names'])
assert pd.read_csv(root/'tables/classical_output_schema.csv').feature.tolist()==pm['classical_feature_names']
series_dictionary=pd.read_csv(root/'tables/monthly_series_dictionary.csv')
# Every saved monthly data column must have a uniquely specified cohort/unit/null convention.
name_column=next(name for name in ['series','column','field'] if name in series_dictionary)
assert series_dictionary[name_column].is_unique
assert set(monthly.columns)-{'loss_month'}<=set(series_dictionary[name_column])
params=load('tables/decomposition_parameters.json')
assert es['decomposition_status'].startswith('completed') and es['source_complete']
reproduction=load('reports/cached_reproduction.json')
assert reproduction['status']=='PASS' and reproduction['fresh_output_tree'] and reproduction['matched_markdown_report']
for path,checksum in reproduction['implementation_checksums'].items():
    assert sha(root/path)==checksum,f'Clean reproduction refers to older implementation: {path}'
y=np.load(root/'data/processed/y_train.npy'); summary=pd.read_csv(root/'tables/target_summary.csv').iloc[0]
assert len(y)==es['training_n']==int(summary['n']) and np.isclose(y.mean(),summary['mean'])
assert np.isclose(np.median(y),summary['median']) and np.isclose(y.sum(),summary['sum_2025'])
tail=pd.read_csv(root/'tables/tail_concentration.csv'); order=np.sort(y)[::-1]
for row in tail.itertuples():
    k=int(np.ceil(len(y)*row.requested_top_fraction))
    assert row.claim_count==k and np.isclose(order[:k].sum()/y.sum(),row.share_total_paid_dollars)
flow=pd.read_csv(root/'tables/cohort_flow.csv'); assert int(flow.excluded.sum())+cs['retained']==cs['downloaded']
# Preserve the original frozen universe through the audit.
baseline_path=root/'provenance/audit_baseline.json'
if baseline_path.exists():
    baseline=json.loads(baseline_path.read_text())
    for path in ['provenance/manifest.json','data/raw/claims.parquet']:
        assert sha(root/path)==baseline['files'][path],f'Frozen source changed during audit: {path}'
# The integrity correction changes X semantics only, never supervision or partitioning.
correction_baseline=root/'provenance/integrity_correction_baseline.json'
correction_invariance=None
if correction_baseline.exists():
    correction=json.loads(correction_baseline.read_text())
    assert sha(root/'data/raw/claims.parquet')==correction['raw_claims_sha256']
    for path,checksum in correction['files'].items():
        if path.startswith('data/processed/y_') or path.startswith('data/processed/id_') or path.endswith('split_assignments.parquet'):
            assert sha(root/path)==checksum,f'Supervision or split changed during semantic correction: {path}'
    old=pd.read_parquet(root/'data/correction_history/pre_integrity_review/data/processed/cohort.parquet')
    corrected=pd.read_parquet(root/'data/processed/cohort.parquet')
    assert old.id.tolist()==corrected.id.tolist()
    pd.testing.assert_frame_equal(old,corrected[old.columns],check_exact=True)
    training=np.load(root/'data/processed/X_train.npy')
    assert np.any(training!=0,axis=0).all(),'Training-all-zero neural column remains exported'
    assert 'occupancy_group' in pm['categorical_features'] and 'occupancyType' not in pm['categorical_features']
    from src.preprocess import occupancy_group
    expected_groups=corrected.occupancyType.map(occupancy_group)
    assert corrected.occupancy_group.equals(expected_groups)
    support=pd.read_csv(root/'tables/training_column_support.csv')
    admin=es['payment_availability_audit']
    assert admin['missing_n']+admin['observed_finite_n']==es['training_universe_n']
    assert admin['missing_reason_present_n']<=admin['missing_n'] and admin['positive_with_reason_n']>0
    ages=pd.read_csv(root/'tables/relationship_age_bins.csv')
    expected_old=int((corrected.split.eq('train') & corrected.building_age.ge(120)).sum())
    assert ages.n.sum()==es['training_n'] and ages.loc[ages.age_band.str.match(r'^\[?120(?:\.0)?'),'n'].sum()==expected_old
    plotted=pd.read_csv(root/'tables/age_plot_display.csv')
    assert plotted.n.sum()==es['training_n'] and plotted.loc[plotted.age_band.str.match(r'^\[?120(?:\.0)?'),'n'].sum()==expected_old
    correction_invariance={'raw_snapshot_unchanged':True,'IDs_targets_splits_unchanged':True,'prior_cohort_fields_identical':True,'raw_occupancy_preserved':True,'no_training_all_zero_neural_columns':True,'age_plot_counts_reconciled':True}
artifacts=[root/'config.json',root/'course_alignment.csv',root/'notebooks/section_1.ipynb',root/'reports/section_1_report.md',root/'reports/section_1_report.html',root/'artifacts/preprocessing_manifest.json']
record={'status':'PASS','checked_utc':datetime.now(timezone.utc).isoformat(),'executed_code_cells':len(code),'notebook_errors':0,'implementation_matches_execution':True,'notebook_narrative_matches_report':True,'figures':len(es['figures']),'inline_report_images':len(es['figures']),'course_alignment_rows':len(alignment),'verified_course_evidence_paths':len(evidence),'software_tests':tests['tests_run'],'cohort':cs,'neural_columns':len(pm['feature_names']),'classical_columns':len(pm['classical_feature_names']),'frozen_source_unchanged':baseline_path.exists(),'integrity_correction_invariance':correction_invariance,'register_rows':len(register),'register_included_predictors':int(register.status.eq('include').sum()),'register_encoded_columns':len(encoded),'isolated_cached_reproduction':'PASS','checksums':{str(path.relative_to(root)):sha(path) for path in artifacts}}
(root/'reports/delivery_audit.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
