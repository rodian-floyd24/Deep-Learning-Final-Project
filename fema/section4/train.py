"""Verify the source release and benchmarks, then fit the prespecified development grid."""
import argparse,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from section4.preflight import verify

def args():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('release-root','benchmark-run','run'):
        p.add_argument('--'+name,type=lambda s: Path(s).expanduser().resolve(),required=True)
    return p.parse_args()

if __name__=='__main__':
    a=args()
    if a.run.is_relative_to(a.release_root) or a.run.is_relative_to(a.benchmark_run): raise ValueError('Use a separate new Section 4 output directory')
    a.run.mkdir(parents=True,exist_ok=False)
    verify(a.release_root,a.benchmark_run,a.run)
    print('Source and benchmark replays verified',flush=True)
    from section4.neural import train
    train(a.release_root,a.run)
