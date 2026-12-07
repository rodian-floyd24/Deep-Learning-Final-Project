"""Reconcile earlier storm predictions and realized payments with strictly retrospective attribution."""
from __future__ import annotations

from math import ceil, fsum
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'section4_storm_modalities'
PREP = ROOT / 'section4_rainfall/claims/prepared'
RELEASE = ROOT / 'section3/inputs/FEMA_NFIP_Section_1_verified_modeling_artifacts/data/processed'
METADATA = ['id','loss_year','policyCount','condominiumCoverageTypeCode']
SUM_COLUMNS = ['observed','baseline','net_gap','under_dollars','over_dollars','squared_error']


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Changed source file {path}')


def exposure(x):
    def classify_coverage(v):
        return np.select([v.isna() | ~np.isfinite(v) | v.lt(0),v.eq(0),v.le(250000),v.le(500000)],
                         ['unavailable','zero','up to $250k','over $250k to $500k'],default='over $500k')
    def classify_units(v):
        return np.select([v.isna() | ~np.isfinite(v) | v.lt(1),v.eq(1)],['unavailable','one insured unit'],
                         default='multiple insured units')
    x['nominal_coverage_band'] = classify_coverage(x.coverage_nominal)
    x['insured_unit_band'] = classify_units(x.policyCount)
    codes = {'A':'association','H':'RCBAP high-rise','L':'RCBAP low-rise','U':'individual condo unit','N':'non-condominium'}
    x['condo_band'] = x.condominiumCoverageTypeCode.astype('string').str.strip().str.upper().map(codes).fillna('missing or unrecognized')
    return x


def table(x, keys, total):
    work = x.assign(under_count=x.net_gap.gt(0),over_count=x.net_gap.lt(0))
    cols = SUM_COLUMNS+['under_count','over_count']
    by = work.groupby(keys,observed=True,dropna=False,sort=True)
    g = by[cols].sum()
    g['claims'] = by.size()
    assert g.claims.sum()==len(x)
    for col in SUM_COLUMNS:
        np.testing.assert_allclose(fsum(g[col]),fsum(x[col]),rtol=1e-12,atol=.02)
    np.testing.assert_allclose(g.net_gap,g.observed-g.baseline,rtol=1e-12,atol=.02)
    np.testing.assert_allclose(g.net_gap,g.under_dollars-g.over_dollars,rtol=1e-12,atol=.02)
    g['net_share'] = g.net_gap/total['net_gap']
    g['gross_under_share'] = g.under_dollars/total['under_dollars']
    g['squared_error_share'] = g.squared_error/total['squared_error']
    g['claim_share'] = g.claims/len(x)
    g['predicted_to_observed'] = g.baseline/g.observed
    g['mean_gap'] = g.net_gap/g.claims
    return g.reset_index()


def main():
    claim_path = OLD/'comparison/paired_test.parquet'
    old_receipt = read_json(OLD/'comparison/score_receipt.json')
    checked(claim_path,old_receipt['files_sha256']['paired_test.parquet'])
    common_path = OLD/'inputs/development.npz'
    checked(common_path,read_json(OLD/'inputs/receipt.json')['sha256']['inputs/development.npz'])
    baseline_receipt = read_json(OLD/'claims/baseline_receipt.json')
    checked(RELEASE/'cohort.parquet',baseline_receipt['source_cohort_sha256'])
    checked(PREP/'metadata_fresh.parquet',read_json(PREP/'fresh_manifest.json')['metadata']['file_sha256'])
    d = pd.read_parquet(claim_path,columns=['id','storm','storm_name','loss_date','county_fips','observed','baseline'])
    assert d.id.is_unique and len(d)==106619 and d.storm.nunique()==12 and d.loss_date.dt.year.between(2021,2024).all()
    assert np.isfinite(d[['baseline','observed']]).all().all() and d[['baseline','observed']].gt(0).all().all()
    hist = pd.read_parquet(RELEASE/'cohort.parquet',columns=METADATA+['totalBuildingInsuranceCoverage'],
                           filters=[('loss_year','>=',2021),('loss_year','<=',2023)])
    hist=hist.rename(columns={'totalBuildingInsuranceCoverage':'coverage_nominal'})
    recent = pd.read_parquet(PREP/'metadata_fresh.parquet',columns=METADATA+['coverage_nominal'],filters=[('loss_year','==',2024)])
    lookup = pd.concat([hist,recent],ignore_index=True)
    assert lookup.id.is_unique
    d=d.merge(lookup,on='id',how='left',validate='one_to_one',indicator=True)
    assert d._merge.eq('both').all() and d.loss_year.eq(d.loss_date.dt.year).all()
    d=d.drop(columns='_merge')
    d=exposure(d)
    with np.load(common_path,allow_pickle=False) as arrays:
        tr=arrays['split']=='train'
        training=arrays['y'][tr]
        assert len(training)==21362 and len(set(arrays['storm'][tr]))==4 and set(arrays['id'][tr]).isdisjoint(d.id)
    percentiles=[.5,.9,.99,.999]
    cutoffs=np.quantile(training,percentiles,method='linear')
    bands=['below training P50','training P50 to P90','training P90 to P99','training P99 to P99.9','at or above training P99.9']
    d['payment_band']=pd.cut(d.observed,[-np.inf,*cutoffs,np.inf],labels=bands,right=False)
    d['net_gap']=d.observed-d.baseline
    d['under_dollars']=d.net_gap.clip(lower=0)
    d['over_dollars']=(-d.net_gap).clip(lower=0)
    d['squared_error']=d.net_gap**2
    d=d.sort_values(['net_gap','id'],ascending=[False,True],ignore_index=True)
    d['shortfall_rank']=np.arange(1,len(d)+1)
    top=[ceil(f*len(d)) for f in (.001,.01,.05,.1)]
    d['rank_band']=pd.cut(d.shortfall_rank,[0,*top,len(d)],labels=['largest 0.1%','next to top 1%','next to top 5%','next to top 10%','remaining records'])
    assert d[top[-1]-1:top[-1]].net_gap.gt(0).all()
    total={c:fsum(d[c]) for c in SUM_COLUMNS}
    total['claims']=len(d)
    total['under_count']=int(d.net_gap.gt(0).sum())
    total['over_count']=int(d.net_gap.lt(0).sum())
    total['exact_count']=int(d.net_gap.eq(0).sum())
    assert total['under_count']+total['over_count']+total['exact_count']==len(d)
    for check in (total['observed']-total['baseline'],total['under_dollars']-total['over_dollars']):
        assert abs(total['net_gap']-check)<.001
    assert round(total['observed']/1e9,2)==12.22 and round(total['baseline']/1e9,2)==5.65
    by_storm=table(d,['storm','storm_name','loss_year'],total).sort_values('net_gap',ascending=False)
    assets={'by_storm.csv':by_storm, 'payment_bands.csv':table(d,['payment_band'],total),
            'shortfall_rank_bands.csv':table(d,['rank_band'],total),'storm_payment_bands.csv':table(d,['storm','storm_name','payment_band'],total)}
    exposure_tabs=[]
    for col in ('nominal_coverage_band','insured_unit_band','condo_band'):
        subset=table(d,[col],total).rename(columns={col:'group'})
        subset.insert(0,'dimension',col)
        exposure_tabs.append(subset)
    assets['intake_exposure.csv']=pd.concat(exposure_tabs,ignore_index=True)
    assets['storm_policy_count.csv']=table(d,['storm','storm_name','insured_unit_band'],total)
    example_cols=['id','storm','storm_name','loss_date','shortfall_rank','observed','baseline','net_gap',
                  'coverage_nominal','policyCount','condo_band','payment_band']
    biggest_under=d.nlargest(10,'net_gap')[example_cols].assign(direction='underforecast')
    biggest_over=d.nsmallest(10,'net_gap')[example_cols].assign(direction='overforecast')
    assets['largest_errors.csv']=pd.concat([biggest_under,biggest_over],ignore_index=True)
    for file,frame in assets.items():
        frame.to_csv(HERE/file,index=False)
    # One keyed row per scored claim. Outcomes and ranked errors are never adjustment predictors.
    d.to_parquet(HERE/'claim_decomposition.parquet',index=False)
    paths=[HERE/name for name in assets]+[HERE/'claim_decomposition.parquet']
    sources=[claim_path,common_path,RELEASE/'cohort.parquet',PREP/'metadata_fresh.parquet']
    facts={'status':'PASS','dollars':'positive observed NFIP building payments and forecasts in constant 2025 USD; coverage bands in nominal contract dollars',
           'alignment':'one-to-one public claim ID and exact loss-year agreement; 2021–2024',
           'totals':total,'original_reported_billions':{'observed':12.22,'predicted':5.65},'training_claims_for_cutoffs':len(training),
           'training_quantiles':dict(zip(['P50','P90','P99','P99.9'],cutoffs.tolist())),
           'rank_ceiling_counts':dict(zip(['0.1%','1%','5%','10%'],top)),
           'signed_definition':'net_gap = observed - baseline = gross shortfalls - gross overpredictions. Net shares divide by the signed portfolio gap.',
           'grouping':'Each table stratifies the full cohort separately. Exposure dimensions and alternative cuts overlap across tables.',
           'scored_source_receipt_sha256':digest(OLD/'comparison/score_receipt.json'),'code_sha256':digest(Path(__file__)),
           'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in sources},'data_sha256':{p.name:digest(p) for p in paths}}
    (HERE/'receipt.json').write_text(json.dumps(facts,indent=2,allow_nan=False)+'\n')
    print(json.dumps(total,indent=2))
    for name in ('by_storm.csv','payment_bands.csv','shortfall_rank_bands.csv','intake_exposure.csv'):
        print(name)
        v=assets[name].copy()
        for col in ('observed','baseline','net_gap','under_dollars','over_dollars'):v[col]=(v[col]/1e6).round(2)
        print(v[[c for c in ['storm_name','payment_band','rank_band','dimension','group','claims','observed','baseline','net_gap','net_share','under_count','squared_error_share'] if c in v]].to_string(index=False))


if __name__=='__main__': main()
