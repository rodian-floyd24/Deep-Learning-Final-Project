"""Run the complete, training/validation-only Section 3 experiment in a new directory."""
import argparse
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from section3.release_contract import RELEASE, verify_release


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--release-archive', type=Path, default=Path.home()/'Downloads'/(RELEASE+'.zip'))
    p.add_argument('--receipt', type=Path, default=Path.home()/'Downloads'/(RELEASE+'.verification.json'))
    p.add_argument('--section2', type=Path, default=Path.home()/'Downloads'/'FEMA_NFIP_Section_2_Literature_Review.md')
    args = p.parse_args()
    for key, value in vars(args).items():
        setattr(args, key, value.expanduser().resolve())
    out = args.output_dir
    if out == args.release_root or out.is_relative_to(args.release_root):
        p.error('Output must be separate from the input release')
    out.mkdir(parents=True, exist_ok=False)
    for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[var] = '4'
    os.environ.update(MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
    print('Replaying the Section 1 archive verifier before training.', flush=True)
    source_hashes = verify_release(args.release_root, args.release_archive, args.receipt, out/'verification')
    print('Verified release. Preparing frozen configuration and training-only fits.', flush=True)
    from section3.experiment import execute
    execute(args, PROJECT, source_hashes)


if __name__ == '__main__':
    main()
