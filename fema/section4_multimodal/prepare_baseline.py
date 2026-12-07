"""Link historical claims to their observed positive payment and original, frozen forecasts."""
import hashlib
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(PROJECT))

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from section4_large_claims.models import experiment as prior


def main():
    design=prior.verify_original()
    state=prior.load_baseline()
    roster=pd.read_csv(HERE/'claim_keys.csv')
    values=[]
    checks={}
    for split in ('train','validation'):
        p=prior.load_part(split,design)
        ids=roster.loc[roster.split.eq(split),'id'].to_numpy(dtype=np.int64)
        rows=pd.Index(p['ids']).get_indexer(ids)
        assert len(rows) and rows.min()>=0 and pd.Index(rows).is_unique
        sub={'ids':ids,'meta':p['meta'].iloc[rows].reset_index(drop=True),
             'X':np.ascontiguousarray(p['X'][rows],dtype=np.float32),
             'classical':np.ascontiguousarray(p['classical'][rows],dtype=float)}
        gamma,b=prior.predict_baseline(sub,design,state)
        assert (gamma>0).all() and (b>0).all() and (p['y'][rows]>0).all()
        values.append(dict(id=ids,X=sub['X'],baseline=b,gamma=gamma,y=p['y'][rows]))
        checks[split]={'rows':len(ids),'historic_input_sha256':p['source_sha256']}
        if split=='validation':
            ref=pd.read_parquet(prior.OLD/'validation_predictions.parquet',columns=['id','hybrid_none','gamma_none'])
            expected=ref.merge(pd.DataFrame({'id':ids,'b':b,'g':gamma}),on='id',validate='one_to_one')
            assert len(expected)
            np.testing.assert_allclose(expected.hybrid_none,expected.b,rtol=1e-6,atol=.01)
            np.testing.assert_allclose(expected.gamma_none,expected.g,rtol=1e-10,atol=1e-7)
            checks[split]['replay_overlap_n']=len(expected)
            checks[split]['max_abs_hybrid_replay_difference_dollars']=float(abs(expected.hybrid_none-expected.b).max())
        del p
    joined={k:np.concatenate([part[k] for part in values],axis=0) for k in values[0]}
    np.testing.assert_array_equal(joined['id'],roster.id)
    payload=HERE/'baseline_inputs.npz'
    np.savez_compressed(payload,**joined)
    info={'status':'PASS','baseline_freeze_sha256':prior.OLD_FREEZE,
          'baseline_inputs_sha256':hashlib.sha256(payload.read_bytes()).hexdigest(),'checks':checks}
    (HERE/'baseline_receipt.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v['rows'] for k,v in checks.items()}))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        main()
