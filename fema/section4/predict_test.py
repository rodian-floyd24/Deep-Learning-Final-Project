"""Produce feature-only test forecasts and bind the released inputs to the inference timing receipt."""
import argparse
import json
import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from section3.release_contract import sha
from section4.neural import replay_or_forecast, json_file


def forecast(root, run):
    cfg=json.loads((run/'neural_config.json').read_text())
    freeze=json.loads((run/'neural_freeze.json').read_text())
    if Path(cfg['release_root']) != root or sha(PROJECT/'section4/predict_test.py')!=freeze['scoring_code_sha256']['section4/predict_test.py']:
        raise ValueError('Release path or inference implementation differs from the pre-test commitment')
    sums={p:d for d,p in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
    names=['data/processed/X_test.npy','data/processed/id_test.npy']
    expected={p:sums[p] for p in names}
    if sha(root/'SHA256SUMS')!=freeze['release_file_manifest_sha256'] or expected[names[0]]!=freeze['test_feature_sha256']:
        raise ValueError('Released test input identities differ from the model freeze')
    if expected[names[1]]!=freeze['ordered_id_references']['test']['sha256']:
        raise ValueError('Test ID reference differs from the freeze')
    if expected!={p:sha(root/p) for p in names}:
        raise ValueError('Test feature or ID digest mismatch before inference')
    replay_or_forecast(root,run,test=True)
    if expected!={p:sha(root/p) for p in names}:
        raise ValueError('Test feature or ID digest changed during inference')
    receipt=run/'test_inference.json'
    data=json.loads(receipt.read_text())
    data.update(release_root=str(root),release_sha256=freeze['release_sha256'],input_file_sha256=expected,neural_freeze_sha256=sha(run/'neural_freeze.json'))
    json_file(receipt,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('release-root','run'):
        parser.add_argument('--'+name,type=lambda p:Path(p).expanduser().resolve(),required=True)
    a=parser.parse_args()
    forecast(a.release_root,a.run)
