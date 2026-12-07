"""Independently check mature claim membership, forecast chronology, paired errors and CPI units."""
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
import gzip
import hashlib
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import re

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
SOURCE = STUDY / 'source'
WEATHER = STUDY / 'weather/published'
SOURCE_ASOF = date(2026, 11, 16)
HYBRID_FREEZE = '3885d144f9c450206a5761dd7cb1c18226d4619c677836023491f7754c7703d6'
EVENTS = {'AL092021': ('LA', 'Ida', '22'), 'AL162023': ('NC', 'Ophelia', '37'), 'AL022024': ('TX', 'Beryl', '48')}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def js(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def day(s):
    return date.fromisoformat(s[:10]) if s else None


def stamp(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00'))


def roster():
    manifest = js(SOURCE/'receipt.json')
    assert not manifest['outcome_amounts_downloaded']
    assert manifest['inputs_sha256'] == sha(SOURCE/'claims.parquet')
    assert manifest['keys_sha256'] == sha(SOURCE/'keys.csv')
    records = {}
    earliest = SOURCE_ASOF.replace(year=SOURCE_ASOF.year-2)
    for sid, (state, name, fips_prefix) in EVENTS.items():
        yr = int(sid[-4:])
        info = manifest['by_storm'][sid]
        registry = set()
        for page in info['pages']:
            fp = SOURCE/page['file']
            assert sha(fp) == page['sha256']
            src = json.loads(gzip.decompress(fp.read_bytes()))
            md = src['metadata']; content = src['NfipClaims']
            assert md['count'] == info['all_positive_state_year']
            assert 'amountPaidOnBuildingClaim gt 0' in md['filter']
            for row in content:
                rid = int(row['id'])
                assert rid not in registry
                registry.add(rid)
                assert row['state'] == state and row['yearOfLoss'] == yr and day(row['asOfDate']) == SOURCE_ASOF
                assert 'amountPaidOnBuildingClaim' not in row
                label = (row['floodEvent'] or '').strip()
                if not (label in (f'Hurricane {name}', f'Tropical Storm {name}') or re.fullmatch(fr'{yr}-\d{{2}}-{name}-(HU|TS)', label)):
                    continue
                loss, opened = day(row['dateOfLoss']), day(row['openDate'])
                if not (loss and opened and loss.year == yr and loss <= opened <= earliest):
                    continue
                cutoff = min(opened, loss+timedelta(days=1))
                county = re.sub(r'\.0$', '', str(row['countyCode']).strip())
                if not re.fullmatch(fips_prefix+r'\d{3}', county):
                    county = 'UNKNOWN'
                key = county+'_'+cutoff.strftime('%Y%m%d')
                assert rid not in records
                records[rid] = (sid, name, county, cutoff.isoformat()+'T00:00:00Z', key, (SOURCE_ASOF-opened).days)
        assert len(registry) == info['all_positive_state_year']
    input_df=pd.read_parquet(SOURCE/'claims.parquet', columns=['id','storm','storm_name','county_fips','cutoff_utc','context_id','maturity_days'])
    assert len(input_df)==len(records)
    assert {int(r.id):tuple(r[1:]) for r in input_df.itertuples(index=False,name='Source')} == records
    context={r['context_id']:(r['county_fips'],r['cutoff_utc']) for r in rows(SOURCE/'keys.csv')}
    assert context=={r[4]:(r[2],r[3]) for r in records.values()}
    return records


def frozen_models():
    original=PROJECT/'section4_rainfall/models/run_01'
    external=STUDY/'hybrid'
    assert sha(original/'model_freeze.json') == HYBRID_FREEZE
    hybrid=js(original/'model_freeze.json')
    for filename, expected in hybrid['model_and_development_files_sha256'].items():
        assert sha(original/filename)==expected
    baseline_info=js(external/'baseline.json')
    assert baseline_info['no_refit'] and baseline_info['observed_id_overlap']==0
    assert baseline_info['model_freeze_sha256']==HYBRID_FREEZE
    assert baseline_info['output_sha256']==sha(external/'baseline.parquet')
    assert baseline_info['input_sha256']==sha(SOURCE/'claims.parquet')
    assert baseline_info['script_sha256']==sha(external/'predict.py')
    prior = PROJECT/'section4_storm_surge/model'
    surge=js(prior/'freeze.json')
    assert js(prior/'verification.json')['input_freeze_sha256']==sha(prior/'freeze.json')
    for f, expected in surge['locked_files_sha256'].items():
        assert sha(PROJECT/f)==expected
    assert surge['threshold_ft']==6 and surge['full_multiplier']==1.1377036499805193
    base=pd.read_parquet(external/'baseline.parquet',columns=['id','baseline'])
    assert base.id.is_unique and (base.baseline>0).all()
    new_ids=set(map(int, base.id))
    for name in ['common_train_ids.npy', 'common_validation_ids.npy']:
        assert new_ids.isdisjoint(map(int,np.load(original/name,allow_pickle=False)))
    for name in ['development', 'test_features', 'later_features']:
        old=pd.read_parquet(PROJECT/'section4_storm_surge/inputs'/(name+'.parquet'), columns=['id','storm'])
        assert new_ids.isdisjoint(map(int,old.id)) and set(EVENTS).isdisjoint(old.storm)
    return base.set_index('id').baseline.to_dict(), surge['full_multiplier']


def metric(r, field):
    actual=fsum(x.observed for x in r)
    total=fsum(getattr(x,field) for x in r)
    err=defaultdict(list)
    for x in r:
        err[x.storm].append((getattr(x,field)-x.observed)**2)
    return dict(n=len(r), storms=len(err), triggered=sum(x.triggered for x in r),
                observed=actual,predicted=total,signed_gap=actual-total,absolute_gap=abs(actual-total),
                claim_rmse=sqrt(fsum(x for l in err.values() for x in l)/len(r)),
                storm_rmse=sqrt(fsum(fsum(l)/len(l) for l in err.values())/len(err)))


def county_signals(records):
    proof=js(WEATHER/'receipt.json')
    for f,expected in proof['release_sha256'].items():
        assert sha(WEATHER/f)==expected
    assert sha(SOURCE/'keys.csv')==proof['source_calendar_sha256']
    bounds={(r['advisory_id'],r['segment']):float(r['upper_ft']) for r in rows(WEATHER/'segments.csv')}
    county_sets=defaultdict(set)
    for r in rows(STUDY/'geography/matches.csv'):
        key=(r['advisory_id'],r['segment'])
        assert bounds[key]==float(r['upper_ft'])
        county_sets[r['advisory_id'],r['county_fips']].add(bounds[key])
    current=defaultdict(list)
    versions=defaultdict(list)
    for r in rows(STUDY/'weather/archive/all_versions.csv'):
        versions[r['storm_id']].append((stamp(r['issued_utc']),r['advisory_id']))
    primary=rows(WEATHER/'active_forecasts.csv')
    selected={(r['cutoff_utc'],r['storm_id']):r for r in primary}
    assert len(selected)==len(primary)
    for date_str in {r[3] for r in records.values()}:
        c=stamp(date_str)
        for sid,system_stamps in versions.items():
            eligible=[(ts,k) for ts,k in system_stamps if c-timedelta(days=1)<ts<c-timedelta(hours=1)]
            if eligible:
                latest=max(t[0] for t in eligible)
                x=selected[date_str,sid]
                assert (latest,x['advisory_id']) in eligible and stamp(x['issued_utc'])==latest
                assert stamp(x['available_utc'])==latest+timedelta(hours=1)
                current[date_str].append(x['advisory_id'])
            else:
                assert (date_str,sid) not in selected
    decisions={}
    for _,_,county,cutoff,key,_ in records.values():
        if key not in decisions:
            levels=[ft for aid in current[cutoff] for ft in county_sets[aid,county]]
            decisions[key]=max(levels) if levels else None
    return decisions


def labels(records):
    # Only executed after the issue and score receipts have been checked.
    nominal={}
    for p in sorted((SOURCE/'payments').glob('*.json.gz')):
        raw=json.loads(gzip.decompress(p.read_bytes()))
        fields=raw['metadata']['select']
        selected = {field.strip() for field in fields.split(',')} if isinstance(fields, str) else set(fields)
        assert selected == {'id','amountPaidOnBuildingClaim','asOfDate'}
        for row in raw['NfipClaims']:
            i=int(row['id'])
            assert i not in nominal
            assert day(row['asOfDate'])==SOURCE_ASOF
            assert isfinite(row['amountPaidOnBuildingClaim']) and row['amountPaidOnBuildingClaim']>0
            nominal[i]=row['amountPaidOnBuildingClaim']
    cpi={int(x['year']):float(x['cpi']) for x in rows(PROJECT/'data/raw/cpi_annual.csv')}
    return {i:nominal[i]*cpi[2025]/cpi[int(vals[0][-4:])] for i,vals in records.items()}


def crosscheck(value, expected, absolute=8e-6):
    error=abs(float(value)-float(expected))
    if error>absolute:
        raise ValueError(f'Reported {value}, independently reconstructed {expected} (difference {error})')
    return error


def subset(name, data):
    if name=='All three storms':
        return data
    if name in {'Ida','Beryl','Ophelia'}:
        return [r for r in data if r.storm_name==name]
    if name=='Beryl and Ophelia':
        return [r for r in data if int(r.storm[-4:])>=2023]
    if name=='Triggered claims':
        return [r for r in data if r.triggered]
    if name.lower().startswith(('omit','without','exclude','leave out','leaving out')):
        excluded=next(v for v in ('Ida','Beryl','Ophelia') if v in name)
        return [r for r in data if r.storm_name!=excluded]
    raise ValueError('Unrecognized score population '+name)


def main():
    if not (HERE/'issue.json').is_file() or not (HERE/'scores_receipt.json').is_file():
        raise RuntimeError('Evaluation is available after the model issue receipt and published scores.')
    issue=js(HERE/'issue.json')
    scoring=js(HERE/'scores_receipt.json')
    assert issue['payments_requested'] is False and issue['issued_sha256']==sha(HERE/'issued.parquet')
    for name, expected_sha in issue['inputs_sha256'].items():
        assert sha(PROJECT/name)==expected_sha
    assert scoring['forecast_issue_sha256']==sha(HERE/'issue.json')
    assert scoring['paired_sha256']==sha(HERE/'pairs.parquet') and scoring['scores_sha256']==sha(HERE/'scores.csv')
    assert stamp(scoring['scored_utc'])>stamp(issue['issued_utc'])
    assert scoring['cpi_sha256']==sha(PROJECT/'data/raw/cpi_annual.csv')
    for detail in scoring['source_pages']:
        assert sha(SOURCE/detail['file'])==detail['sha256']
    issued=pd.read_parquet(HERE/'issued.parquet')
    assert issued.id.is_unique and 'observed' not in issued and 'amountPaidOnBuildingClaim' not in issued
    records=roster()
    base,multiplier=frozen_models()
    signal=county_signals(records)
    targets=labels(records)
    paired=pd.read_parquet(HERE/'pairs.parquet')
    assert paired.id.is_unique
    assert set(issued.id)==set(paired.id)==set(base)==set(records)==set(targets)
    by_id=issued.set_index('id',verify_integrity=True)
    pairs=list(paired.itertuples(index=False))
    level_count=Counter()
    max_label_delta=0.0
    for r in pairs:
        sid,name,county,cutoff,key,maturity=records[r.id]
        ft=signal[key]
        trigger=ft is not None and ft>=6
        level_count['No local match' if ft is None else 'At least 6 ft' if trigger else 'Below 6 ft']+=1
        expected=base[r.id]*multiplier if trigger else base[r.id]
        assert r.storm==sid and r.storm_name==name and r.triggered==trigger
        assert r.baseline==base[r.id] and r.adjusted==expected
        assert (ft is None and pd.isna(r.surge_ft)) or r.surge_ft==ft
        a=by_id.loc[r.id]
        assert a.baseline==r.baseline and a.adjusted==r.adjusted and a.triggered==r.triggered
        assert (pd.isna(a.surge_ft) and pd.isna(r.surge_ft)) or a.surge_ft==r.surge_ft
        max_label_delta=max(max_label_delta,crosscheck(r.observed,targets[r.id]))
    report=rows(HERE/'scores.csv')
    scopes={r['scope'] for r in report}
    assert {'All three storms','Ida','Beryl','Ophelia','Beryl and Ophelia','Triggered claims'}<=scopes
    assert len(report)==2*len(scopes)
    worst=0
    comparisons=0
    all_results={}
    for scope in sorted(scopes):
        sample=subset(scope,pairs)
        b=metric(sample,'baseline')
        for model in ['baseline','adjusted']:
            (row,)=[r for r in report if r['scope']==scope and r['model']==model]
            est=b if model=='baseline' else metric(sample,model)
            expected=dict(claims=est['n'], gap_closed=b['absolute_gap']-est['absolute_gap'],
                          delta_claim_rmse=est['claim_rmse']-b['claim_rmse'],delta_storm_rmse=est['storm_rmse']-b['storm_rmse'])
            expected.update({k:v for k,v in est.items() if k!='n'})
            pass_study=expected['gap_closed']>0 and expected['delta_claim_rmse']<=0 and expected['delta_storm_rmse']<=0
            assert (row['joint_pass'].lower()=='true')==pass_study
            for key,v in expected.items():
                e=crosscheck(row[key],v)
                worst=max(worst,e)
                comparisons+=1
            if model=='adjusted':
                all_results[scope]=pass_study
    baseline_info=js(STUDY/'hybrid/baseline.json')
    proof=dict(status='PASS', verified_at_utc=datetime.now(timezone.utc).isoformat(),
               data_as_of=str(SOURCE_ASOF), minimum_followup_days=min(r[-1] for r in records.values()),
               claims=len(records), counties_and_cutoffs=len(signal), memberships_from_raw_feature_pages=True,
               levels=dict(level_count), triggered_by_storm=dict(Counter(r.storm_name for r in pairs if r.triggered)),
               actual_cutoffs=len({r[3] for r in records.values()}), original_hybrid_freeze_sha256=HYBRID_FREEZE,
               full_multiplier=multiplier, recomputed_frozen_forecasts=len(pairs),
               independent_target_reconversion_max_abs_usd=max_label_delta,
               independent_fsum_scalar_comparisons=comparisons,largest_abs_discrepancy_usd=worst,
               recomputed_joint_criterion=all_results, baseline_forecast_sha256=baseline_info['output_sha256'],
               issue_sha256=sha(HERE/'issue.json'), source_payment_pages={p.name:sha(p) for p in sorted((SOURCE/'payments').glob('*.json.gz'))},
               pairs_sha256=sha(HERE/'pairs.parquet'), scores_sha256=sha(HERE/'scores.csv'),audit_script_sha256=sha(Path(__file__)))
    (HERE/'audit.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':
    main()
