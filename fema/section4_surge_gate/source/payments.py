"""Retrieve and align nominal targets only after the gate and issued vectors have been frozen."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import gzip
import json
import pandas as pd
from inputs import HERE,ASOF,release,pages


def main():
    ev=HERE.parent/'evaluation'
    issue_path=ev/'issue.json'
    issue=json.loads(issue_path.read_text())
    issued=ev/'issued.parquet'
    assert issue['issued_sha256']==release.sha(issued), 'Forecast file must match pre-score freeze'
    source=json.loads((HERE/'receipt.json').read_text())
    assert source['inputs_sha256']==release.sha(HERE/'claims.parquet')
    features=pd.read_parquet(HERE/'claims.parquet',columns=['id','storm'])
    records=pd.read_parquet(issued,columns=['id'])
    assert set(features.id)==set(records.id) and len(features)==len(records) and features.id.is_unique and records.id.is_unique
    keys=sorted({(v['state'],v['year']) for v in source['by_storm'].values() if v['status']=='eligible'})
    assert all(yr!=2025 for _,yr in keys)
    if release.api.signature()!=source['release']:raise ValueError('The OpenFEMA release has changed')
    with ThreadPoolExecutor(3) as pool:
        groups=dict(zip(keys,pool.map(lambda k:pages(k,'payments',['id','amountPaidOnBuildingClaim','asOfDate']),keys)))
    assert release.api.signature()==source['release']
    all_rows=[];logs={}
    for (state,year),(d,paylog) in groups.items():
        label=f'{state}_{year}'
        expected=[]
        for page in source['state_year_features'][label]:
            p=HERE/page['file']
            assert release.sha(p)==page['sha256']
            with gzip.open(p,'rt') as stream:
                expected.extend(r['id'] for r in json.load(stream)['NfipClaims'])
        assert expected==d.id.tolist()
        assert release.date(d.asOfDate).eq(pd.Timestamp(ASOF,tz='UTC')).all()
        assert d.amountPaidOnBuildingClaim.gt(0).all()
        all_rows.append(d[['id','amountPaidOnBuildingClaim']])
        logs[label]=paylog
    all_rows=pd.concat(all_rows,ignore_index=True)
    assert all_rows.id.is_unique
    aligned=features[['id']].merge(all_rows,how='left',validate='one_to_one',on='id')
    assert aligned.amountPaidOnBuildingClaim.gt(0).all() and aligned.id.tolist()==features.id.tolist()
    dest=HERE/'payments.parquet'
    aligned.to_parquet(dest.with_suffix('.partial'),index=False);dest.with_suffix('.partial').replace(dest)
    proof=dict(scoring_data_retrieved_utc=datetime.now(timezone.utc).isoformat(),as_of=ASOF,counts=len(aligned),target='amountPaidOnBuildingClaim, nominal USD',
               issue_sha256=release.sha(issue_path),input_sha256=source['inputs_sha256'],output_sha256=release.sha(dest),
               state_year_payment_pages=logs,source_code_sha256=release.sha(Path(__file__)))
    (HERE/'payment_receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('Acquired',len(aligned),'paired payments after forecast freeze.',flush=True)

if __name__=='__main__':main()
