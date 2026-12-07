"""Score the supplemental frozen weather interpretation on the identical paired cohort."""
import json
import pandas as pd
from score import HERE, sha, read, summarize
def main():
    w=read(HERE/'wording_issue.json')
    assert w['issued_sha256']==sha(HERE/'wording_issued.parquet')
    original=read(HERE/'score_receipt.json')
    assert original['pairs_sha256']==sha(HERE/'pairs.parquet')
    alt=pd.read_parquet(HERE/'wording_issued.parquet')
    orig=pd.read_parquet(HERE/'pairs.parquet',columns=['id','observed','baseline','six_foot','height_gate','claim_gate'])
    d=alt.merge(orig,on='id',how='left',validate='one_to_one',suffixes=('','_primary'))
    assert len(d)==len(orig) and d.observed.gt(0).all() and d.baseline.eq(d.baseline_primary).all()
    d[['id','storm','storm_name','baseline','six_foot','height_gate','claim_gate','surge_ft','observed']].to_parquet(HERE/'wording_pairs.parquet',index=False)
    active=d[d.storm.isin(d.loc[d.surge_ft.ge(6),'storm'])]
    result=summarize(d,'All storms')+summarize(d[d.storm_name.eq('Florence')],'Florence')+summarize(active,'Active storms')
    for r in result:
        arm=r['arm']
        rows=d if r['scope']=='All storms' else d[d.storm_name.eq('Florence')] if r['scope']=='Florence' else active
        r['changed_if_wording_relaxed']=int(rows[arm].ne(rows[arm+'_primary']).sum())
    pd.DataFrame(result).to_csv(HERE/'wording_scores.csv',index=False)
    print(pd.DataFrame(result)[:4][['arm','raised','changed_if_wording_relaxed','gap_reduction','delta_claim_rmse','delta_storm_rmse','joint_pass']].to_string(index=False))
if __name__=='__main__':main()
