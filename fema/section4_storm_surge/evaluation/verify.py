"""Independently reconstruct paired outcome checks, storm metrics and the county/time trigger."""
from math import fsum,sqrt,isclose
from pathlib import Path
import json
import numpy as np
import pandas as pd
import hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parent
MODEL=ROOT/'model'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):return isclose(float(a),float(b),rel_tol=3.e-12,abs_tol=3.e-5)

def verify_contexts():
    keys=pd.read_csv(ROOT/'inputs/county_cutoff_forecasts.csv',dtype={'county_fips':str},keep_default_na=False)
    bulletins=pd.read_csv(ROOT/'archive/advisories.csv',dtype={'advisory_id':str})
    geog=pd.read_csv(ROOT/'geography/segment_counties.csv',dtype={'county_fips':str})
    ix={}
    for (aid,c),g in geog.groupby(['advisory_id','county_fips']):
        ix[aid,c]=float(g.upper_ft.max())
    bulletins['issued']=pd.to_datetime(bulletins.issued_utc,format='mixed',utc=True)
    bulletins['available']=pd.to_datetime(bulletins.available_utc,format='mixed',utc=True)
    versions=pd.read_csv(ROOT/'archive/all_versions.csv',dtype={'advisory_id':str})
    for c in ['issued_utc','available_utc','wmo_utc']:
        versions[c]=pd.to_datetime(versions[c],format='mixed',utc=True)
    n=0
    for cut,rows in keys.groupby('cutoff_utc'):
        t=pd.Timestamp(cut)
        permitted=versions[versions.available_utc.lt(t)&versions.issued_utc.gt(t-pd.Timedelta(hours=24))]
        vintage=permitted.sort_values(['issued_utc','wmo_utc','advisory_id'],na_position='first').groupby('storm_id',as_index=False).tail(1)
        clock_basis=set(vintage.advisory_id)
        eligible=bulletins[bulletins.available.lt(t) & bulletins.issued.gt(t-pd.Timedelta(hours=24))]
        grouped=[]
        for _,v in eligible.groupby('storm_id'):
            grouped.append(v.nlargest(len(v),'issued').loc[lambda s:s.issued==v.issued.max()].advisory_id.to_list())
        for row in rows.itertuples():
            assert set(row.eligible_advisories.split('|'))- {''}=={i for hs in grouped for i in hs}==clock_basis
            highs=[]
            for batch in grouped:
                variants=[ix.get((ad,row.county_fips)) for ad in batch]
                if None not in variants and len(set(variants))==1:highs.append(variants[0])
            exp=max(highs) if highs else None
            assert (row.surge_ft=='' if exp is None else float(row.surge_ft)==exp)
            n+=1
    return n

def audit():
    score=read(HERE/'score_receipt.json')
    assert score['status']=='PASS' and score['commit']==sha(HERE/'commit.json')
    for f,v in score['files'].items():assert sha(HERE/f)==v
    n_ctx=verify_contexts()
    summary=pd.read_csv(HERE/'summary.csv').set_index(['panel','arm'])
    bystorm=pd.read_csv(HERE/'by_storm.csv').set_index(['panel','arm'])
    omit=pd.read_csv(HERE/'leave_one_out.csv').set_index(['panel','arm'])
    checked=0;error=0.
    for s in ['training','validation','test','later']:
        pairs=pd.read_parquet(HERE/(s+'_pairs.parquet')).sort_values('id')
        issued=pd.read_parquet(MODEL/(s+'_forecasts.parquet')).sort_values('id')
        for col in issued:np.testing.assert_array_equal(pairs[col],issued[col])
        if s=='test':
            ref=PROJECT/'section4_storm_modalities/claims/withheld'
            assert sha(ref/'test_labels.parquet')==read(ref/'receipt.json')['test_labels_sha256']
            orig=pd.read_parquet(ref/'test_labels.parquet').set_index('id')
            np.testing.assert_array_equal(orig.loc[pairs.id,'y'],pairs.observed)
        if s=='later':
            meta=read(PROJECT/'section4_storm_gap/fresh/feature_receipt.json')
            ids=np.load(PROJECT/meta['original_id_ref'],allow_pickle=False)
            ys=np.load(PROJECT/meta['raw_target_ref'],allow_pickle=False)
            loc=pd.Index(ids).get_indexer(pairs.id)
            assert (loc>=0).all()
            np.testing.assert_array_equal(ys[loc],pairs.observed)
        per=pairs.groupby('storm_name')
        ref_tot={};sse={};obs={};size={}
        arms=list(summary.loc[s].index)
        for name,rows in per:
            amount=rows.observed.to_numpy(dtype=float);obs[name]=fsum(amount);size[name]=len(rows)
            for arm in arms:
                px=rows[arm].to_numpy(dtype=float)
                sse[name,arm]=fsum((px-amount)**2)
                ref_tot[name,arm]=fsum(px)
        panels=[(summary,s,list(obs))]
        panels.extend((bystorm,name,[name]) for name in obs)
        if s=='test':
            panels.extend((omit,name,[n for n in obs if n!=name]) for name in obs)
            for key,mask in [('2021–2023',pairs.storm.str.endswith(('2021','2022','2023'))),
                             ('2024',pairs.storm.str.endswith('2024')),('after original validation openings',pairs.storm.str.endswith(('2023','2024')))]:
                panels.append((summary,key,sorted(set(pairs.loc[mask,'storm_name']))))
        for tbl,panel,names in panels:
            for arm in arms:
                r=tbl.loc[(panel,arm)]
                y=fsum(obs[n] for n in names);pred=fsum(ref_tot[n,arm] for n in names)
                nrow=sum(size[n] for n in names)
                rm=sqrt(fsum(sse[n,arm] for n in names)/nrow)
                sm=sqrt(fsum(sse[n,arm]/size[n] for n in names)/len(names))
                b=tbl.loc[(panel,'baseline')]
                for v,w in [(r.n,nrow),(r.observed,y),(r.predicted,pred),(r.signed_gap,y-pred),(r.claim_rmse,rm),(r.storm_rmse,sm)]:
                    assert close(v,w),(s,panel,arm,v,w)
                    checked+=1
                error=max(error,abs(r.claim_rmse-rm),abs(r.storm_rmse-sm))
                assert bool(r.joint_pass)==bool(r.gap_reduction>0 and r.delta_claim_rmse<=0 and r.delta_storm_rmse<=0)
    result={'status':'PASS','county_cutoffs_reconstructed':n_ctx,'numeric_checks':checked,
        'maximum_rmse_discrepancy_usd':error,'historical_and_later_source_payments_reproduced':True,
        'scoring_receipt':sha(HERE/'score_receipt.json'),'code_sha256':sha(Path(__file__))}
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':audit()
