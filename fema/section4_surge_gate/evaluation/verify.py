"""Independent source joins, forecast reconstruction, input-boundary checks and compensated paired RMSE audit."""
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from math import fsum, sqrt, log, isfinite
import csv
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parent
ARMS=['baseline','six_foot','height_gate','claim_gate']

def read(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def clock(value):return datetime.fromisoformat(value.replace('Z','+00:00'))
def pages(records,root):
    for pg in records:
        p=root/pg['file']
        assert sha(p)==pg['sha256']
        with gzip.open(p,'rt') as f:yield from json.load(f)['NfipClaims']

def decision(raw,b,height,freeze):
    six=height>=6
    if six:
        cover=raw['totalBuildingInsuranceCoverage']
        logged=log(float(cover)) if cover and isfinite(float(cover)) and float(cover)>0 else float('nan')
        elevation=raw['elevatedBuildingIndicator']
        if isinstance(elevation,(str,bool)):
            elevation={'true':1.,'1':1.,'false':0.,'0':0.}.get(str(elevation).lower(),float('nan'))
        elif elevation is None:elevation=float('nan')
        vals=[height,log(b),logged,float(elevation)]
        vals2=[v if isfinite(v) else freeze['medians'][i] for i,v in enumerate(vals)]
        vals2.extend(float(not isfinite(vals[ix])) for ix in freeze['missing_feature_indices'])
        advantage=fsum([freeze['intercept']]+[(v-c)/s*w for v,c,s,w in zip(vals2,freeze['weighted_center'],freeze['weighted_scale'],freeze['coefficients'],strict=True)])
        claim=advantage>0
    else:claim=False
    return claim

def score_case(d,forecasts):
    y=d.observed.to_numpy()
    p=d[forecasts].to_numpy()
    sq=(y-p)**2
    seen={}
    for name,ix in d.groupby('storm').indices.items():
        seen[name]=fsum(sq[ix])/len(ix)
    predicted=fsum(p);observed=fsum(y)
    return dict(n=len(d),storms=len(seen),raised=int((p>d.baseline.to_numpy()).sum()),observed=observed,
        predicted=predicted,gap=observed-predicted,absolute_gap=abs(observed-predicted),claim_rmse=sqrt(fsum(sq)/len(sq)),
        storm_rmse=sqrt(fsum(seen.values())/len(seen)))

def main():
    out=pd.read_parquet(HERE/'pairs.parquet').sort_values('id').reset_index(drop=True)
    issued=pd.read_parquet(HERE/'issued.parquet').sort_values('id').reset_index(drop=True)
    source=ROOT/'source'
    meta=read(source/'receipt.json')
    pay=read(source/'payment_receipt.json')
    issue=read(HERE/'issue.json')
    freeze=read(ROOT/'claim_rule/freeze.json')
    wx=read(ROOT/'rule/freeze.json')
    original=read(PROJECT/'section4_storm_surge/model/freeze.json')
    original_factor=original['full_multiplier']
    assert original_factor==freeze['factor']==wx['full_multiplier']==1.1377036499805193
    assert wx['threshold_ft']==9. and freeze['threshold_ft']==6. and freeze['penalty']==0.1
    assert clock(pay['scoring_data_retrieved_utc'])>clock(issue['issued_utc'])>clock(freeze['frozen_utc'])
    assert clock(issue['issued_utc'])>clock(wx['frozen_utc'])
    assert sha(HERE/'issued.parquet')==issue['issued_sha256'] and sha(HERE/'issue.json')==pay['issue_sha256']
    for p,h in issue['input_sha256'].items():assert sha(PROJECT/p)==h
    for p,h in freeze['source_sha256'].items():assert sha(PROJECT/p)==h
    assert not freeze['new_storm_data_read'] and not freeze['data_2025_used'] and not wx['uses_2025_loss_records']
    assert not set(freeze['fit_storms'])&set(out.storm) and out.yearOfLoss.lt(2025).all()
    for name in ['baseline','six_foot','height_gate','claim_gate','storm','storm_name','id']:
        assert out[name].equals(issued[name]),name
    assert issued.id.is_unique and out.id.is_unique
    # Rebuild the roster using explicit identifiers and the original age-at-opening condition.
    src_rows={}
    source_by_storm=defaultdict(set)
    groups={key:list(pages(log,source)) for key,log in meta['state_year_features'].items()}
    for storm,note in meta['by_storm'].items():
        name=note['name']; st=note['state']; year=note['year']
        if note['status']!='eligible': continue
        labels={f'Hurricane {name}',f'Tropical Storm {name}'}
        if name=='Alberto' and year==2024:labels.add('June TS Alberto')
        for item in groups[f'{st}_{year}']:
            label=(item.get('floodEvent') or '').strip()
            fields=label.split('-')
            alternate=len(fields)==4 and fields[0]==str(year) and fields[2].lower()==name.lower() and fields[3].upper() in ('TS','HU')
            if label not in labels and not alternate:continue
            if any(not item.get(c) for c in ('dateOfLoss','openDate','asOfDate')):continue
            loss=clock(item['dateOfLoss']).date(); opened=clock(item['openDate']).date(); asof=clock(item['asOfDate']).date()
            if not(loss.year==year and loss<=opened<=asof.replace(year=asof.year-2)):continue
            assert item['id'] not in src_rows
            src_rows[item['id']]=item
            source_by_storm[storm].add(item['id'])
        assert len(source_by_storm[storm])==note['eligible']
    assert set(src_rows)==set(out.id)==set(issued.id)
    base=pd.read_parquet(ROOT/'hybrid/baseline.parquet').set_index('id')['baseline']
    np.testing.assert_array_equal(base.loc[out.id].to_numpy(),out.baseline.to_numpy())
    assert sha(ROOT/'hybrid/baseline.parquet')==read(ROOT/'hybrid/baseline.json')['output_sha256']
    nominals={}
    for key,pg in pay['state_year_payment_pages'].items():
        rr=list(pages(pg,source))
        assert [r['id'] for r in rr]==[r['id'] for r in groups[key]]
        for r in rr:
            if r['id'] in src_rows:
                assert r['asOfDate']==src_rows[r['id']]['asOfDate']
                nominals[r['id']]=float(r['amountPaidOnBuildingClaim'])
    assert set(nominals)==set(src_rows)
    cpis={int(row['year']):float(row['cpi']) for row in csvrows(PROJECT/'data/raw/cpi_annual.csv')}
    # Start from the exact published dates and segments, rebuilding support for every context.
    per_advisory=defaultdict(lambda:defaultdict(list))
    for r in csvrows(ROOT/'geography/matches.csv'):
        per_advisory[r['advisory_id']][r['county_fips']].append(float(r['upper_ft']))
    expected_weather={}
    active=csvrows(ROOT/'weather/published/active_forecasts.csv')
    for r in active:
        cutoff=clock(r['cutoff_utc']);when=clock(r['issued_utc']);available=clock(r['available_utc'])
        assert cutoff-timedelta(days=1)<when and available>=when+timedelta(hours=1) and available<cutoff
        for county,ranges in per_advisory[r['advisory_id']].items():
            key=r['cutoff_utc'][:10],county
            expected_weather[key]=max(expected_weather.get(key,0),max(ranges))
    deltas=[]
    decisions=defaultdict(int)
    support=set()
    for row in out.itertuples():
        raw=src_rows[row.id]; loss=clock(raw['dateOfLoss']).date(); opened=clock(raw['openDate']).date(); cutoff=min(opened,loss+timedelta(days=1)).isoformat()
        county=str(raw['countyCode']) if raw['countyCode'] else 'UNKNOWN'
        key=cutoff,county;support.add(key)
        height=expected_weather.get(key,float('nan'))
        assert (not isfinite(height) and not isfinite(row.surge_ft)) or height==row.surge_ft,(key,height,row.surge_ft)
        b=row.baseline
        assert isfinite(b) and b>0
        six=height>=6
        strict=height>=9
        claim=decision(raw,b,height,freeze)
        for arm,uses in [('six_foot',six),('height_gate',strict),('claim_gate',claim)]:
            assert getattr(row,arm)==(b*original_factor if uses else b),(row.id,arm)
            decisions[arm]+=int(uses)
        check=nominals[row.id]*cpis[2025]/cpis[int(row.yearOfLoss)]
        deltas.append(abs(row.observed-check))
    assert max(deltas)<1e-7
    scorefile=HERE/'scores.csv'
    score_rows=csvrows(scorefile)
    eligible={name for name,v in out.groupby('storm').surge_ft if v.ge(6).any()}
    scopes={'All storms':out,'Active storms':out[out.storm.isin(eligible)],'Six-foot claims':out[out.surge_ft.ge(6)]}
    for name,g in out.groupby('storm_name'):
        scopes[name]=g;scopes['Without '+name]=out[out.storm_name.ne(name)]
    assert {(r['scope'],r['arm']) for r in score_rows}=={(k,a) for k in scopes for a in ARMS},'Scope or arm lost'
    largest=0.; checks=0; passed={}
    for row in score_rows:
        scope,arm=row['scope'],row['arm']
        panel=scopes[scope]
        old=score_case(panel,'baseline');actual=score_case(panel,arm)
        actual.update(gap_reduction=old['absolute_gap']-actual['absolute_gap'],delta_claim_rmse=actual['claim_rmse']-old['claim_rmse'],
                      delta_storm_rmse=actual['storm_rmse']-old['storm_rmse'])
        joint=actual['gap_reduction']>0 and actual['delta_claim_rmse']<=0 and actual['delta_storm_rmse']<=0
        assert joint==(row['joint_pass'].lower()=='true')
        if arm=='claim_gate':passed[scope]=bool(joint)
        for k,v in actual.items():
            diff=abs(v-float(row[k]));largest=max(largest,diff);checks+=1
            assert diff<1e-4,(scope,arm,k,v,row[k])
    allocation=csvrows(HERE/'equal_dollars.csv')
    assert {r['scope'] for r in allocation}==set(scopes)
    for r in allocation:
        d=scopes[r['scope']]
        eligible_b=d.loc[d.surge_ft.ge(6),'baseline']
        extra=fsum(d.claim_gate-d.baseline);budget=fsum(eligible_b)
        mult=1+extra/budget if budget else 1
        ctrl=d.assign(audit_uniform=np.where(d.surge_ft.ge(6),d.baseline*mult,d.baseline))
        c=score_case(ctrl,'audit_uniform');g=score_case(d,'claim_gate')
        for m in ['claim_rmse','storm_rmse']:
            for label,expected in [('gate_',g[m]),('uniform_',c[m]),('delta_',g[m]-c[m])]:
                diff=abs(expected-float(r[label+m]));assert diff<1e-4
                largest=max(largest,diff);checks+=1
    alt_receipt=read(HERE/'wording_issue.json')
    assert clock(alt_receipt['committed_utc'])<clock(pay['scoring_data_retrieved_utc']) and alt_receipt['primary_issue_sha256']==sha(HERE/'issue.json')
    assert alt_receipt['issued_sha256']==sha(HERE/'wording_issued.parquet') and alt_receipt['primary_target_join_completed'] is False
    alt=pd.read_parquet(HERE/'wording_pairs.parquet').sort_values('id').reset_index(drop=True)
    alt_issued=pd.read_parquet(HERE/'wording_issued.parquet').sort_values('id').reset_index(drop=True)
    assert out.id.equals(alt.id) and out.observed.equals(alt.observed)
    for c in ['id','surge_ft','baseline','six_foot','height_gate','claim_gate']:assert alt_issued[c].equals(alt[c])
    alt_local=dict(expected_weather)
    additional=defaultdict(list)
    for r in csvrows(ROOT/'weather/wording/additional_matches.csv'):
        additional[r['advisory_id']].append((r['county_fips'],float(r['upper_ft'])))
    for r in active:
        for county,ft in additional[r['advisory_id']]:
            key=r['cutoff_utc'][:10],county
            alt_local[key]=max(alt_local.get(key,0),ft)
    for row in alt.itertuples():
        raw=src_rows[row.id]
        cutoff=min(clock(raw['openDate']).date(),clock(raw['dateOfLoss']).date()+timedelta(days=1)).isoformat()
        key=cutoff,str(raw['countyCode'] or 'UNKNOWN')
        h=alt_local.get(key,float('nan'))
        assert (not isfinite(h) and not isfinite(row.surge_ft)) or h==row.surge_ft
        for arm,uses in [('six_foot',h>=6),('height_gate',h>=9),('claim_gate',decision(raw,row.baseline,h,freeze))]:
            assert getattr(row,arm)==(row.baseline*original_factor if uses else row.baseline)
    active_names=set(alt.loc[alt.surge_ft.ge(6),'storm'])
    subs={'All storms':alt,'Florence':alt[alt.storm_name.eq('Florence')],'Active storms':alt[alt.storm.isin(active_names)]}
    alt_scores=csvrows(HERE/'wording_scores.csv')
    assert {(r['scope'],r['arm']) for r in alt_scores}=={(k,a) for k in subs for a in ARMS}
    alt_pass={}
    for r in alt_scores:
        old=score_case(subs[r['scope']],'baseline');new=score_case(subs[r['scope']],r['arm'])
        new.update(gap_reduction=old['absolute_gap']-new['absolute_gap'],delta_claim_rmse=new['claim_rmse']-old['claim_rmse'],delta_storm_rmse=new['storm_rmse']-old['storm_rmse'])
        pass_alt=new['gap_reduction']>0 and new['delta_claim_rmse']<=0 and new['delta_storm_rmse']<=0
        assert pass_alt==(r['joint_pass'].lower()=='true')
        if r['arm']=='claim_gate':alt_pass[r['scope']]=bool(pass_alt)
        for k,v in new.items():
            diff=abs(v-float(r[k]));assert diff<1e-4
            largest=max(largest,diff);checks+=1
    proof=dict(status='PASS',supplemental_claim_gate_joint_pass=alt_pass,wording_pairs_sha256=sha(HERE/'wording_pairs.parquet'),verified_utc=datetime.now(timezone.utc).isoformat(),n=len(out),fresh_storms=out.storm.nunique(),county_cutoff_contexts=len(support),frozen_source_claim_decisions_replayed=dict(decisions),observed_source_dollar_max_abs_discrepancy=max(deltas),
               compensated_score_comparisons=checks,maximum_score_discrepancy_usd=largest,independent_claim_gate_joint_pass=passed,
               primary_vector_committed_before_payment_request=True,both_vectors_committed_before_payment_join=True,
               wording_vector_committed_after_partial_raw_download=True,source_cohort_and_payment_ids_reconstructed=True,exclude_2025=True,
               pairs_sha256=sha(HERE/'pairs.parquet'),scores_sha256=sha(scorefile),auditor_sha256=sha(Path(__file__)))
    (HERE/'audit.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2),flush=True)
if __name__=='__main__':main()
