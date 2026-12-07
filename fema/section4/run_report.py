"""Rebuild the paper, notebook and figures using the saved joint evaluation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from section4.train import args
from section4.final_evaluation import verify_output
from section4.report import build
from section4.audit import audit

if __name__ == '__main__':
    a = args()
    verify_output(a.run/'final')
    build(a.run,a.benchmark_run,a.release_root)
    audit(a.run,a.benchmark_run)
    print('Validated Section 4 report, notebook, figures and diagnostic tables',flush=True)
