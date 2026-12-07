"""Auditable cohort construction. No outcome distribution inspection in held-out data."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def save_table(df, root, name):
    p=Path(root)/'tables'/f'{name}.csv'; p.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(p,index=False)


def build_cohort(raw, cpi, root, config, event_field=None):
    root=Path(root); d=raw.copy(); n=len(d)
    (root/'data/processed').mkdir(parents=True,exist_ok=True)
    first=pd.Series('',index=d.index,dtype='object'); flow=[]
    def exclude(mask,reason):
        selected=mask.fillna(False)&first.eq(''); first.loc[selected]=reason
        flow.append({'first_exclusion_reason':reason,'excluded':int(selected.sum()),
                     'retained_after_rule':int(first.eq('').sum()),'denominator_downloaded':n,
                     'percent_of_downloaded':100*selected.sum()/n})
    exclude(d.id.isna(),'missing_record_id')
    # Exact row equality is distinct from matching predictor profiles.
    exact=d.duplicated(keep='first'); exclude(exact,'confirmed_duplicate_record_copy')
    conflicts=d.loc[~exact].id.duplicated(keep=False)
    bad_ids=d.loc[~exact].loc[conflicts,'id']
    exclude(d.id.isin(bad_ids),'conflicting_duplicate_identifier_quarantine')
    from .preprocess import occupancy_group
    d['occupancy_group']=d.occupancyType.map(occupancy_group)
    raw_dates=d.dateOfLoss.copy()
    d['dateOfLoss']=pd.to_datetime(raw_dates,errors='coerce',utc=True,format='mixed').dt.tz_localize(None)
    d['loss_date_invalid']=d.dateOfLoss.isna()
    d['loss_year']=d.dateOfLoss.dt.year
    exclude(d.loss_date_invalid,'unusable_loss_date')
    exclude(d.state.ne(config['state']),'wrong_state')
    exclude(~d.loss_year.between(config['loss_year_start'],config['loss_year_end']),'loss_date_outside_scope')
    d['loss_year_disagrees']=d.loss_year.ne(pd.to_numeric(d.yearOfLoss,errors='coerce'))
    exclude(d.loss_year_disagrees,'loss_date_year_disagreement_quarantine')
    payment=pd.to_numeric(d.amountPaidOnBuildingClaim,errors='coerce')
    d['amountPaidOnBuildingClaim']=payment
    exclude(payment.isna(),'missing_or_unparseable_building_payment')
    exclude(payment.notna()&~np.isfinite(payment),'nonfinite_building_payment')
    exclude(payment.lt(0),'negative_building_payment')
    exclude(payment.eq(0),'zero_building_payment')
    d['split']=np.select([d.loss_year.between(config['loss_year_start'],config['training_end']),d.loss_year.between(config['training_end']+1,config['validation_end']),d.loss_year.between(config['validation_end']+1,config['loss_year_end'])],['train','validation','test'],default='unassigned')
    event_rows=[]; boundary_ids=[]
    # Caller must establish official semantics before passing a field.
    event_fields=event_field if isinstance(event_field,list) else [event_field] if event_field else []
    for field in event_fields:
        if field not in d: continue
        eligible=d.loc[first.eq('') & d[field].notna()].copy()
        eligible['event_key']=eligible[field].astype(str).str.strip()
        eligible=eligible[~eligible.event_key.isin(['','0','0.0','None','nan'])]
        rank={'train':0,'validation':1,'test':2}
        for key,g in eligible.groupby('event_key'):
            splits=sorted(g.split.unique(),key=rank.get)
            if len(splits)>1:
                keep=splits[0]; ids=g.loc[g.split.ne(keep),'id']; boundary_ids.extend(ids.tolist())
                event_rows.append({'field':field,'event':key,'splits':','.join(splits),
                                   'records':len(g),'embargo_records':len(ids),'earliest_partition':keep})
    boundary_ids=list(set(boundary_ids))
    exclude(d.id.isin(boundary_ids),'boundary_event_embargo')
    save_table(pd.DataFrame(event_rows,columns=['field','event','splits','records','embargo_records','earliest_partition']),root,'event_overlap')
    d['first_exclusion_reason']=first
    save_table(pd.DataFrame(flow),root,'cohort_flow')
    ledger=d.loc[first.ne(''),['id','dateOfLoss','yearOfLoss','split','first_exclusion_reason']]
    ledger.to_parquet(root/'data/processed/exclusion_ledger.parquet',index=False)
    # Lossless excluded full rows available in raw plus compact ID ledger.
    d.loc[first.ne('')].to_parquet(root/'data/processed/excluded_records.parquet',index=False)
    construction=pd.to_datetime(d.originalConstructionDate,errors='coerce',utc=True,format='mixed').dt.tz_localize(None)
    d['construction_date_invalid']=construction.isna()&d.originalConstructionDate.notna()
    d['construction_after_loss']=construction.gt(d.dateOfLoss)
    age=(d.dateOfLoss-construction).dt.days/365.2425
    d['age_uncertain_gt200']=age.gt(config['maximum_supported_age'])
    d['construction_january1']=construction.dt.month.eq(1)&construction.dt.day.eq(1)
    d['building_age']=age.mask(age.lt(0)|d.age_uncertain_gt200)
    coverage=pd.to_numeric(d.totalBuildingInsuranceCoverage,errors='coerce')
    d['coverage_invalid']=coverage.lt(0)|(~np.isfinite(coverage)&coverage.notna())
    d['coverage_zero']=coverage.eq(0)
    coverage=coverage.mask(d.coverage_invalid)
    # Annual-average factors, immutable original dollar columns retained.
    cpi=cpi.copy(); cpi.columns=[str(c).lower() for c in cpi.columns]
    val=next(c for c in ['cpi','annual_average','value','cpi_u'] if c in cpi.columns)
    cpi['year']=pd.to_numeric(cpi.year).astype(int); cpi[val]=pd.to_numeric(cpi[val])
    assert cpi.year.is_unique and (cpi[val].gt(0)&np.isfinite(cpi[val])).all(), 'CPI must be unique, finite and strictly positive'
    mapping=cpi.set_index('year')[val]
    assert set(range(config['loss_year_start'],config['loss_year_end']+1))|{config['price_year']} <= set(mapping.index)
    base=float(mapping.loc[config['price_year']])
    d['cpi_loss_year']=d.loss_year.map(mapping); d['cpi_2025']=base
    d['inflation_factor']=base/d.cpi_loss_year
    d['target_2025']=payment*d.inflation_factor
    d['log_target_2025']=np.log(d.target_2025.where(d.target_2025.gt(0)))
    d['coverage_2025']=coverage*d.inflation_factor
    d['payment_exceeds_coverage']=payment.gt(coverage)&coverage.notna()
    d['countyCode']=d.countyCode.map(lambda x:str(x).strip().removesuffix('.0') if pd.notna(x) else None)
    d['county_invalid']=~d.countyCode.fillna('').str.fullmatch(r'12\d{3}')
    county_path=root/'data/raw/florida_counties.csv'
    if county_path.exists():
        valid_counties=set(pd.read_csv(county_path,dtype=str).countyCode)
        d['county_invalid']=d.county_invalid|~d.countyCode.isin(valid_counties)
    pre=d.preFirmIndicator.map({True:True,False:False,1:True,0:False})
    post=d.postFIRMConstructionIndicator.map({True:True,False:False,1:True,0:False})
    d['firm_indicator_agreement_review']=pre.notna()&post.notna()&pre.eq(post)
    # preFirm definition is ambiguous; do not infer complementarity or overwrite postFIRM.
    d['countyCode']=d.countyCode.mask(d.county_invalid & d.countyCode.notna(),'__UNKNOWN_DOCUMENTATION__')
    quality=[]
    def q(label,mask,den=n):
        quality.append({'check':label,'count':int(mask.sum()),'denominator':den,'percent':100*mask.sum()/den if den else None})
    q('exact_duplicate_rows',exact); q('identifiers_with_conflicting_rows',d.id.isin(bad_ids)); q('loss_date_parse_failure',d.loss_date_invalid)
    for key in ['loss_year_disagrees','construction_date_invalid','construction_after_loss','construction_january1','age_uncertain_gt200','county_invalid','coverage_invalid','coverage_zero','payment_exceeds_coverage','firm_indicator_agreement_review']:
        q(key,d[key])
    q('target_missing_or_unparseable',payment.isna()); q('target_nonfinite_nonmissing',payment.notna()&~np.isfinite(payment))
    q('target_observed_zero',payment.eq(0)); q('target_negative',payment.lt(0)&np.isfinite(payment)); q('target_finite_positive',payment.gt(0)&np.isfinite(payment))
    raw_candidates=[c for c in config['categorical_features']+['occupancyType','originalConstructionDate','totalBuildingInsuranceCoverage'] if c in raw]
    q('repeated_raw_candidate_profile_beyond_first',raw.duplicated(raw_candidates))
    save_table(pd.DataFrame(quality),root,'data_quality')
    sentinel=pd.DataFrame([{'field':'elevationDifference','documented_sentinel':9999,'count':int(pd.to_numeric(raw.elevationDifference,errors='coerce').eq(9999).sum()),'denominator_downloaded':n,'action':'audit-only; excluded from core inputs','source':'FEMA v3 dictionary'}]) if 'elevationDifference' in raw else pd.DataFrame()
    save_table(sentinel,root,'documented_sentinel_audit')
    schema=[]
    for col in raw:
        s=raw[col]; schema.append({'field':col,'dtype':str(s.dtype),'rows':n,'missing':int(s.isna().sum()),'unique_nonmissing':int(s.nunique()),'example_types':','.join(sorted(s.dropna().map(lambda v:type(v).__name__).unique()))})
    save_table(pd.DataFrame(schema),root,'raw_schema_audit')
    # Date spikes flagged for inspection; no undocumented sentinel asserted.
    save_table(d.groupby('originalConstructionDate',dropna=False).size().sort_values(ascending=False).head(20).rename('record_count').reset_index(),root,'construction_date_spikes')
    for col in ['occupancyType','ratedFloodZone','numberOfFloorsInTheInsuredBuilding','foundationType','basementEnclosureCrawlspaceType','preFirmIndicator','postFIRMConstructionIndicator','elevatedBuildingIndicator']:
        save_table(raw[col].value_counts(dropna=False).rename_axis('raw_value').reset_index(name='records'),root,'codes_'+col)
    audit_cohort_details(raw,d,root,config,first,event_fields)
    kept=d.loc[first.eq('')].copy()
    assert len(kept)+len(ledger)==n and kept.id.is_unique
    assert kept.target_2025.gt(0).all() and np.isfinite(kept.target_2025).all()
    assert kept.state.eq(config['state']).all() and kept.loss_year.between(config['loss_year_start'],config['loss_year_end']).all()
    kept['loss_year']=kept.loss_year.astype(int)
    kept.to_parquet(root/'data/processed/cohort.parquet',index=False)
    kept[['id','dateOfLoss','split']].to_parquet(root/'data/processed/split_assignments.parquet',index=False)
    split=kept.groupby('split').agg(records=('id','size'),first_loss=('dateOfLoss','min'),last_loss=('dateOfLoss','max')).reset_index()
    split['seed_for_sampling_only']=config['seed']; save_table(split,root,'split_audit')
    summary={'downloaded':n,'retained':len(kept),'excluded':len(ledger),'splits':kept.split.value_counts().to_dict(),
             'event_field':event_field,'boundary_event_groups':len(event_rows),'boundary_event_embargo_records':len(boundary_ids),
             'cpi_2025':base,'exact_duplicates':int(exact.sum()),'conflicting_id_records':int(d.id.isin(bad_ids).sum())}
    (root/'tables/cohort_summary.json').write_text(json.dumps(summary,indent=2,default=str))
    return kept,d,summary


def audit_cohort_details(raw,d,root,config,first,event_fields):
    """Expose source availability and cleaning counts without held-out target EDA."""
    from .preprocess import canonical, MISSING
    root=Path(root); payment=d.amountPaidOnBuildingClaim; n=len(d)
    eligible=d.loc[first.eq('')]; train=eligible.loc[eligible.split.eq('train')]
    quality=[]
    for name in ['construction_date_invalid','construction_after_loss','construction_january1','age_uncertain_gt200','county_invalid','coverage_invalid','coverage_zero','payment_exceeds_coverage','firm_indicator_agreement_review']:
        quality.append({'check':name,'count':int(train[name].sum()),'denominator':len(train),'percent':100*train[name].mean(),'population':'retained training positive-payment records'})
    suspect=train.originalConstructionDate.astype('string').str.startswith('1492-10-12').fillna(False)
    quality.append({'check':'construction_1492_10_12_uncertain','count':int(suspect.sum()),'denominator':len(train),'percent':100*suspect.mean(),'population':'retained training positive-payment records'})
    save_table(pd.DataFrame(quality),root,'training_quality_summary')
    date_rows=[]
    for col in ['dateOfLoss','originalConstructionDate','originalNBDate','openDate','mostRecentPaymentDate','mostRecentRecoveryDate']:
        if col not in raw: continue
        parsed=pd.to_datetime(raw[col],errors='coerce',utc=True,format='mixed')
        for population,mask in [('downloaded universe',pd.Series(True,index=raw.index)),('retained training',d.index.isin(train.index))]:
            sub=raw.loc[mask,col]; psub=parsed.loc[mask]; denom=len(sub)
            date_rows.append({'field':col,'population':population,'denominator':denom,'missing_count':int(sub.isna().sum()),'unparseable_nonmissing_count':int((sub.notna()&psub.isna()).sum()),'parsed_count':int(psub.notna().sum()),'minimum_parsed':str(psub.min()),'maximum_parsed':str(psub.max()),'january1_count':int((psub.dt.month.eq(1)&psub.dt.day.eq(1)).sum())})
    save_table(pd.DataFrame(date_rows),root,'date_parsing_audit')
    parse=pd.to_datetime(raw.originalConstructionDate,errors='coerce',utc=True,format='mixed')
    source_year=pd.to_numeric(raw.originalConstructionDate.astype('string').str.extract(r'^(\d{4})',expand=False),errors='coerce')
    suspicious=(raw.originalConstructionDate.notna()&parse.isna())|source_year.lt(1800)
    details=raw.loc[suspicious,['id','originalConstructionDate']].copy()
    details['source_year_text']=source_year.loc[suspicious]
    details['parse_unusable']=parse.loc[suspicious].isna()
    details['reason']='Undocumented early or unparseable construction date; uncertainty flag, no documented sentinel asserted'
    details['action']='Age unavailable if unparsable or exceeds the configured age uncertainty threshold; record retained if target eligible'
    details.to_parquet(root/'data/processed/construction_date_uncertainty_ledger.parquet',index=False)
    g=details.groupby('originalConstructionDate',dropna=False).size().rename('records').reset_index()
    g['denominator_downloaded']=n; g['percent_downloaded']=100*g.records/n
    g['documented_sentinel']=False;g['decision']='Do not invent date; preserve source and mark age uncertainty'
    save_table(g,root,'construction_date_uncertainty')
    years=pd.to_numeric(raw.yearOfLoss,errors='coerce')
    avail=[]
    for year,idx in years.groupby(years).groups.items():
        part=raw.loc[idx]
        for col in raw:
            missing=part[col].isna(); denom=len(part)
            avail.append({'source_loss_year':int(year),'field':col,'denominator_published_records':denom,'missing_count':int(missing.sum()),'observed_count':int((~missing).sum()),'missing_percent':100*missing.mean(),'scope':'source availability audit only; no held-out outcome distribution or association'})
    save_table(pd.DataFrame(avail),root,'raw_field_availability_by_year')
    split_rows=[]
    for split,g in d.groupby('split',dropna=False):
        p=pd.to_numeric(g.amountPaidOnBuildingClaim,errors='coerce'); finite=np.isfinite(p); denom=len(g)
        row={'split':split,'downloaded_records':denom,'missing_or_unparseable':int(p.isna().sum()),'nonfinite_nonmissing':int((p.notna()&~finite).sum()),'observed_zero':int(p.eq(0).sum()),'finite_negative':int((p.lt(0)&finite).sum()),'finite_positive':int((p.gt(0)&finite).sum()),'retained_records':int((first.loc[g.index]=='').sum()),'denominator':'downloaded records assigned to this loss-date partition'}
        for key in ['missing_or_unparseable','nonfinite_nonmissing','observed_zero','finite_negative','finite_positive','retained_records']:row[key+'_percent']=100*row[key]/denom
        split_rows.append(row)
    save_table(pd.DataFrame(split_rows),root,'target_eligibility_by_split')
    coverage=[]; inventory=[]
    for field in event_fields:
        if field not in d:continue
        for population,part in [('downloaded universe',d),('positive-payment before event embargo',d.loc[first.eq('')|first.eq('boundary_event_embargo')])]:
            for split,g in part.groupby('split'):
                keys=g[field].astype('string').str.strip().str.replace(r'\.0$','',regex=True)
                valid=keys.notna()&~keys.isin(['','0','None','nan'])
                coverage.append({'field':field,'population':population,'split':split,'denominator_records':len(g),'populated_valid_records':int(valid.sum()),'missing_or_zero_records':int((~valid).sum()),'populated_percent':100*valid.mean(),'unique_populated_groups':keys[valid].nunique()})
        part=d.loc[first.eq('')|first.eq('boundary_event_embargo')].copy();part['_event_key']=part[field].astype('string').str.strip().str.replace(r'\.0$','',regex=True)
        part=part[part._event_key.notna()&~part._event_key.isin(['','0','None','nan'])]
        for key,g in part.groupby('_event_key'):
            inventory.append({'field':field,'event_key':key,'records':len(g),'first_loss_date':g.dateOfLoss.min(),'last_loss_date':g.dateOfLoss.max(),'partitions':','.join(sorted(g.split.unique())),'partition_count':g.split.nunique()})
    save_table(pd.DataFrame(coverage),root,'event_field_coverage')
    save_table(pd.DataFrame(inventory),root,'event_group_inventory')
    codes=[]
    for col in dict.fromkeys(config['categorical_features']+['occupancyType']):
        if col not in raw:continue
        states=raw[col].map(lambda x:canonical(x,col))
        for (value,state),count in pd.DataFrame({'raw_value':raw[col].astype('string').fillna('<SOURCE_MISSING>'),'canonical_state':states}).value_counts(dropna=False).items():
            codes.append({'field':col,'raw_value':value,'canonical_state':state,'records':int(count),'denominator_downloaded':n,'percent_downloaded':100*count/n,'interpretation':'missing' if state==MISSING else 'undocumented code' if state=='__UNKNOWN_DOCUMENTATION__' else 'documented category'})
    save_table(pd.DataFrame(codes),root,'category_code_audit')
