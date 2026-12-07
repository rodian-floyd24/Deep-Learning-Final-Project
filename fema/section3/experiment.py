"""Freeze the development design, train, verify, and publish the Section 3 outputs."""
from datetime import datetime, timezone
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from threadpoolctl import threadpool_info, threadpool_limits
from section3.benchmark_models import make_spec, run_models
from section3.data_access import load_development, training_design
from section3.release_contract import ARCHIVE_SHA, sha, write_json

REVIEW_SHA = '5b40e1155cfa9729d062edb775422557c900c331ed6d96a18fab9f7ceeb47d33'
PACKAGES = ['numpy','scipy','pandas','pyarrow','scikit-learn','joblib','threadpoolctl','packaging',
            'matplotlib','Pillow','Markdown','beautifulsoup4','tabulate','nbformat','nbclient','ipykernel','jupyter-client']


def now():
    return datetime.now(timezone.utc).isoformat()


def execute(args, project, source_hashes):
    root, out = args.release_root, args.output_dir
    checks = out/'verification'
    if sha(args.section2) != REVIEW_SHA:
        raise ValueError('The supplied Section 2 file differs from the audited revision')
    shutil.copy2(args.section2,checks/'audited_section2.md')
    references=json.loads((project/'section3/reference_materials.json').read_text())
    if any(sha(project/rel)!=digest for rel,digest in references.items()):
        raise ValueError('Project reference material differs from the reviewed source')
    write_json(checks/'reference_materials.json',references)
    spec = make_spec(root)
    if spec['target']['unit'] != '2025 USD' or len(spec['feature_names'])!=108 or spec['neural_width']!=115:
        raise ValueError('Target or schema contract mismatch')
    code = Path(__file__).parent
    libraries = {p:md.version(p) for p in PACKAGES}
    cpu = {'platform':platform.platform(), 'machine':platform.machine(), 'logical_cpus':os.cpu_count(),
           'processor':platform.processor(), 'python':sys.version, 'executable':sys.executable}
    if sys.platform=='darwin':
        for prop in ['hw.physicalcpu','hw.memsize','machdep.cpu.brand_string']:
            cpu[prop]=subprocess.check_output(['sysctl','-n',prop],text=True).strip()
    with threadpool_limits(limits=4):
        environment = {'python_hardware':cpu, 'versions':libraries, 'thread_limit':4,
                       'native_thread_pools':threadpool_info(),
                       'thread_environment':{k:os.environ[k] for k in os.environ if k.endswith('NUM_THREADS') or k=='VECLIB_MAXIMUM_THREADS'}}
        write_json(checks/'environment.json',environment)
        (out/'requirements.txt').write_text(''.join(f'{p}=={v}\n' for p,v in libraries.items()))
        spec.update(release_root=str(root),output_dir=str(out),archive_path=str(args.release_archive),
                    receipt_path=str(args.receipt),section2_path=str(args.section2),release_sha256=ARCHIVE_SHA,
                    section2_sha256=REVIEW_SHA,receipt_sha256=sha(args.receipt),threads=4,
                    reference_materials_sha256=sha(checks/'reference_materials.json'),
                    environment_sha256=sha(checks/'environment.json'),
                    schema_hashes={p:source_hashes['tables/'+p] for p in ['output_schema.csv','classical_output_schema.csv']},
                    fitting_code_sha256={f:sha(code/f) for f in ['run_benchmarks.py','release_contract.py','data_access.py','benchmark_models.py','experiment.py']},
                    dev_loader_partitions=['train','validation'], test_score_status='deferred to Section 4')
        spec['diagnostic_policy'].update(quantile_method='linear for outcome thresholds', calibration_edges='inverse empirical CDF on projected training predictions; merge repeated edges, infinite outer endpoints', tail_boundary='at or above', subgroup_fields=['loss_year','occupancy_group','countyCode'])
        if len(spec['candidates'])!=21 or len(set(c['candidate_id'] for c in spec['candidates']))!=21:
            raise ValueError('Expected 21 distinct prespecified candidates')
        write_json(out/'benchmark_config.json',spec)
        config_sha = sha(out/'benchmark_config.json')
        write_json(checks/'prefit_commitment.json',{'frozen_utc':now(),'config_sha256':config_sha,
                   'candidate_count':21,'outcome_scoring_started':False})
        dev=load_development(root)
        write_json(checks/'design.json',training_design(dev['train']))
        print('Frozen specification '+config_sha+'. Fitting 21 configurations.',flush=True)
        winners=run_models(dev,spec,out)
        from section3.delivery import freeze_models, validate_models, finish
        freeze_models(root,out,spec,winners)
        validate_models(root,out,dev,spec,source_hashes)
        from section3.benchmark_diagnostics import build_diagnostics
        build_diagnostics(dev,spec,out)
        from section3.benchmark_report import build_report
        build_report(out,project)
        finish(project,root,out,spec,source_hashes)
    print('Section 3 complete: '+str(out),flush=True)
