"""Rebuild in an isolated output directory and compare empirical artifacts.

The immutable raw directory is read through a symlink; metadata/config are copied.
No analysis result is copied into the clean output tree. This catches hidden
reliance on preexisting processed tables, arrays or fitted artifacts.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil,sys,tempfile,time
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from src.pipeline import run

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
started=datetime.now(timezone.utc).isoformat();timer=time.monotonic()
with tempfile.TemporaryDirectory(prefix='nfip_clean_reproduction_') as temp:
    clean=Path(temp);(clean/'data').mkdir();(clean/'data/raw').symlink_to(root/'data/raw',target_is_directory=True)
    shutil.copytree(root/'provenance',clean/'provenance')
    shutil.copy2(root/'config.json',clean/'config.json');shutil.copy2(root/'course_alignment.csv',clean/'course_alignment.csv')
    cohort,preprocessing,eda,checks=run(clean)
    reference=json.loads((root/'tables/cohort_summary.json').read_text())
    assert cohort==reference
    arrays=[]
    for path in sorted((root/'data/processed').glob('*.npy')):
        assert np.array_equal(np.load(path),np.load(clean/'data/processed'/path.name),equal_nan=True),path.name
        arrays.append(path.name)
    tables=['cohort_flow.csv','target_summary.csv','tail_concentration.csv','monthly_panel.csv','classical_components.csv','stl_components.csv','feature_register.csv','preprocessing_decisions.csv','event_field_coverage.csv','coverage_transform_evidence.csv','monthly_series_dictionary.csv','occupancy_code_crosswalk.csv','occupancy_codes_by_split.csv','categorical_state_diagnostics.csv','payment_availability_training.csv','payment_missingness_by_year.csv','payment_missingness_by_occupancy.csv','payment_missingness_by_county.csv','nonpayment_reason_training.csv','relationship_age_bins.csv','age_plot_display.csv']
    for name in tables:
        pd.testing.assert_frame_equal(pd.read_csv(root/'tables'/name),pd.read_csv(clean/'tables'/name),check_exact=False,rtol=1e-12,atol=1e-12)
    assert (root/'reports/section_1_report.md').read_text()==(clean/'reports/section_1_report.md').read_text()
    record={'status':'PASS','started_utc':started,'elapsed_seconds':time.monotonic()-timer,'fresh_output_tree':True,'raw_source_read_only':'symlink to unchanged frozen directory; metadata copied','prediction_models_trained':False,'array_files_compared':arrays,'tables_compared':tables,'matched_markdown_report':True,'retained_records':cohort['retained'],'neural_columns':len(preprocessing['feature_names']),'classical_columns':len(preprocessing['classical_feature_names']),'checks_passed':sum(value=='PASS' for value in checks.values()),'implementation_checksums':{str(path.relative_to(root)):sha(path) for path in sorted((root/'src').glob('*.py'))+[root/'config.json']}}
(root/'reports/cached_reproduction.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
