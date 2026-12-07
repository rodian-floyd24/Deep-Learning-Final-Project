"""Independently replay the six small policy-feature checkpoints on the validation partition."""
import hashlib
import json
from pathlib import Path

from experiment import data, nn, np, pd, torch

HERE=Path(__file__).resolve().parent
out=HERE/'run_01'
torch.set_num_threads(1)
inputs,anchor,y,ids,_=data('validation')
params=json.loads((out/'preprocessing.json').read_text())
inputs[:,:3]=np.where(np.isfinite(inputs[:,:3]),inputs[:,:3],params['medians'])
inputs[:,:3]=(inputs[:,:3]-params['centers'])/params['scales']
saved=pd.read_parquet(out/'validation_paired.parquet').set_index('id')
np.testing.assert_array_equal(ids,saved.index)
checks={}
for metrics in pd.read_csv(out/'metrics.csv',float_precision='round_trip').itertuples():
    arm,seed=metrics.arm,metrics.seed
    x=inputs.copy()
    if arm=='control': x[:,2:]=0.
    name=f'{arm}_{seed}'
    net=nn.Sequential(nn.Linear(x.shape[1],6),nn.Tanh(),nn.Linear(6,1))
    checkpoint=out/(name+'.pt')
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    with torch.inference_mode():
        adj=np.log(4)*torch.tanh(net(torch.tensor(x,dtype=torch.float32))[:,0])
    pred=anchor*np.exp(adj.numpy().astype(float))
    np.testing.assert_array_equal(pred,saved[name])
    np.testing.assert_allclose(np.sqrt(np.mean((y-pred)**2)),metrics.rmse,rtol=1e-13)
    checks[name]=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert len(checks)==6
(out/'replay.json').write_text(json.dumps(dict(status='PASS',validation_n=len(ids),checkpoint_sha256=checks),indent=2)+'\n')
print('All six validation checkpoint replays passed.')
