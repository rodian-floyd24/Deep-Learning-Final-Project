"""Build an inspectable, staged Section 1 notebook from the current narrative.

Run only after a successful cached pipeline rebuild; execute the new notebook
from a fresh kernel using scripts/execute_notebook.py. No outputs are copied.
"""
from pathlib import Path
import json
import nbformat as nbf

root=Path(__file__).resolve().parents[1]
report=(root/'reports/section_1_report.md').read_text()
es=json.loads((root/'tables/eda_summary.json').read_text())
nb=nbf.v4.new_notebook(); cells=[]
def md(value): cells.append(nbf.v4.new_markdown_cell(value))
def code(value): cells.append(nbf.v4.new_code_cell(value.strip()))

md('''# Florida NFIP: Section 1

This notebook executes the original-source **positive observed building-payment severity** study in separate, inspectable stages: source validation, cohort construction and chronological splitting, preprocessing, training-only EDA, and final checks. It does not fit prediction models. The intended information class is conservative building and coverage characteristics; the extract is retrospective and does not reconstruct values available at notification.

The supplied final-project guidelines, p.1, establish Section 1(a–c). Exact inspected course pages/slides/notebook sections appear beside decisions below and in `../course_alignment.csv`. All empirical findings are recomputed from the frozen full cohort, never from software fixtures.''')
code('''from pathlib import Path
import sys,json
ROOT=Path.cwd()
if not (ROOT/'config.json').exists(): ROOT=ROOT.parent
if not (ROOT/'config.json').exists(): raise RuntimeError('Run from the project root or notebooks/ directory')
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from IPython.display import display,Image
for name in ['data/processed','artifacts','tables','figures','reports']:
    (ROOT/name).mkdir(parents=True,exist_ok=True)
config=json.loads((ROOT/'config.json').read_text())
print('Frozen scope and split rules:')
print(json.dumps(config,indent=2))''')
a=report.index('## (a)'); b=report.index('## (b)'); c=report.index('## (c)'); fig=report.index('### Figures and interpretation'); end=report.index('## Verification, limitations')
md(report[a:b])
md('''### 1. Verify the complete original-source snapshot

The cached verifier checks source-response and auxiliary-data integrity before analysis. It performs no new download. The complete selected universe is loaded before positive-payment selection; the source dictionary supplies original field types and meanings. Dates and target eligibility are audited in the next stage.''')
code('''from src.acquire import verify_cached
manifest=verify_cached(ROOT)
raw=pd.read_parquet(ROOT/'data/raw/claims.parquet')
cpi=pd.read_csv(ROOT/'data/raw/cpi_annual.csv')
dictionary=json.loads((ROOT/'provenance/dictionary.json').read_text())
assert len(raw)==manifest['records']
print(f'Downloaded universe: {len(raw):,} published records × {raw.shape[1]} fields')
print('Source refresh:',manifest['source_signature']['lastDataSetRefresh'])
display(pd.DataFrame(dictionary)[['name','type','description']])
display(cpi[['year','cpi','period','factor_to_2025']])''')
md(report[b:c])
md('''### 2. Audit eligibility and freeze date-based splits

A target is never imputed. Confirmed retrieval copies, conflicting IDs, unusable dates, missing/nonfinite/nonpositive payments and verified boundary-event overlaps have distinct first-exclusion rules. The construction below saves the full excluded records, ledger, QC flags and split assignments. Neither outcome distributions nor associations in validation/test are used for development decisions.''')
code('''from src.cohort import build_cohort
cohort,universe,cohort_summary=build_cohort(raw,cpi,ROOT,config,event_field=['eventDesignationNumber','ficoNumber'])
universe.to_parquet(ROOT/'data/processed/audited_universe.parquet',index=False)
print(json.dumps(cohort_summary,indent=2,default=str))
display(pd.read_csv(ROOT/'tables/cohort_flow.csv'))
display(pd.read_csv(ROOT/'tables/data_quality.csv'))
display(pd.read_csv(ROOT/'tables/split_audit.csv'))
display(pd.read_csv(ROOT/'tables/event_overlap.csv'))''')
md('''### 3. Fit preprocessing on training claims only

One row is one retained published record. Numeric medians, scaling statistics, category vocabularies, rare levels and removal rules are fitted using `split == 'train'`. Output matrices exclude targets, IDs and audit labels. Raw occupancy codes are preserved outside X; the documented common occupancy_group enters X. Unsupported states retain distinct diagnostics, but training-all-zero columns are removed before matrix export. The target remains unscaled positive 2025 USD; its one-dimensional shape is appropriate for a future scalar regression output.''')
code('''from src.preprocess import run_preprocessing
preprocessor,preprocessing=run_preprocessing(cohort,ROOT,config,dictionary)
for split,shape in preprocessing['shapes'].items():
    print(f'{split}: X={shape["X"]}; y={shape["y"]}; classical={shape["X_classical"]}')
display(pd.read_csv(ROOT/'tables/output_schema.csv'))
display(pd.read_csv(ROOT/'tables/feature_register.csv')[lambda frame:frame.status.eq('include')])
print('Training-fitted means:',preprocessing['means'])
print('Training-fitted scales:',preprocessing['scales'])
print('Columns omitted because training-all-zero:',preprocessing['neural_all_zero_drops'])
display(pd.read_csv(ROOT/'tables/occupancy_code_crosswalk.csv'))
display(pd.read_csv(ROOT/'tables/occupancy_codes_by_split.csv'))
display(pd.read_csv(ROOT/'tables/categorical_state_diagnostics.csv'))''')
md(report[c:fig])
md('''### 4. Compute training-only descriptive analysis

All target distributions, associations, group comparisons, transformation evidence and temporal components below use the fixed training period. The monthly source universe is identified separately from the positive-payment modeling cohort; unknown payment totals are not filled with zeros. Centered smoothers and decomposition components never enter X.''')
code('''from src.eda import run_eda
eda=run_eda(universe,cohort,ROOT,source_complete=manifest['snapshot_stable'] and manifest['records']==len(raw))
display(pd.read_csv(ROOT/'tables/target_summary.csv').T.rename(columns={0:'training estimate'}))
display(pd.read_csv(ROOT/'tables/tail_concentration.csv'))
display(pd.read_csv(ROOT/'tables/monthly_panel.csv').head(12))
print('Decomposition:',eda['decomposition_status'])
display(pd.read_csv(ROOT/'tables/payment_availability_training.csv'))
display(pd.read_csv(ROOT/'tables/nonpayment_reason_training.csv',dtype={'reason_code':'string'}))
display(pd.read_csv(ROOT/'tables/age_plot_display.csv'))''')
for caption in es['captions']:
    md(f"### Figure {caption['figure']}. {caption['title']}\n\n**Observed:** {caption['visible']}\n\n**Prediction relevance:** {caption['prediction_relevance']}\n\n**Limitation:** {caption['limitation']}\n\n**Later modeling implication:** {caption['later_modeling_implication']}")
    code(f"display(Image(filename=str(ROOT/{caption['path']!r})))")
md(report[end:])
md('''### 5. Verify and regenerate the matched reports

These checks recompute integrity relationships and inspect held-out transformations without evaluating predictive performance. The report generator uses the computed summaries and captions. Separate software tests use synthetic values only to verify behavior, never to supply findings.''')
code('''from src.verify import verify_outputs
from src.report import write_reports
verification=verify_outputs(ROOT,cohort,preprocessor)
write_reports(ROOT,cohort_summary,preprocessing,eda,verification)
display(pd.DataFrame({'check':list(verification),'result':list(verification.values())}))
display(pd.read_csv(ROOT/'course_alignment.csv'))
assert all(value=='PASS' or value.startswith('LIMITATION') for value in verification.values())
print('Section 1 artifacts verified. No prediction models were fitted.')''')
nb.cells=cells
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}}
nbf.write(nb,root/'notebooks/section_1.ipynb')
print(f'Built staged notebook: {len(cells)} cells, {sum(cell.cell_type=="code" for cell in cells)} code cells; execution required.')
