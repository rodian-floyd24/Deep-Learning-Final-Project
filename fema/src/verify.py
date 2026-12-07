"""Integrity checks on full artifacts; held-out outcomes used only for eligibility."""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from .preprocess import UNKNOWN, MISSING, DOCUMENTATION_UNKNOWN, get_feature_series



# Independently stated from official FEMA definitions, deliberately separate from
# preprocessing implementation so arithmetic/crosswalk mistakes are detectable.
RESIDENTIAL_OCCUPANCY_CODES=frozenset({'1','2','3','11','12','13','14','15','16'})
NONRESIDENTIAL_OCCUPANCY_CODES=frozenset({'4','6','17','18','19'})


def expected_common_occupancy(value):
    if pd.isna(value) or str(value).strip()=='': return MISSING
    code=str(value).strip().removesuffix('.0')
    if code in RESIDENTIAL_OCCUPANCY_CODES:return 'residential'
    if code in NONRESIDENTIAL_OCCUPANCY_CODES:return 'nonresidential'
    return DOCUMENTATION_UNKNOWN


def verify_categorical_semantics(cohort,pre):
    """Independent feature-only checks: semantics and learned input support.

    This does not use any response values, including in held-out partitions.
    Training support is defined by actual activation, not by a reserved name.
    """
    checks={}
    def check(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks[name]='PASS'
    train=cohort.loc[cohort.split.eq('train')]
    check('raw occupancy excluded from X','occupancyType' not in pre.categorical)
    check('common occupancy group included','occupancy_group' in pre.categorical)
    expected=cohort.occupancyType.map(expected_common_occupancy)
    check('common occupancy agrees with independently specified official-code grouping',
          'occupancy_group' in cohort and cohort.occupancy_group.equals(expected))
    check('both common occupancy meanings have training support',
          {'residential','nonresidential'}<=set(expected.loc[train.index]))
    full=pre.transform_full(train)
    expected_indices=np.flatnonzero(np.any(full!=0,axis=0)).tolist()
    check('neural activation projection fitted exactly on training',pre.neural_indices==expected_indices)
    check('neural feature names follow conceptual projection',pre.feature_names==[pre.full_feature_names[i] for i in expected_indices])
    check('never-active conceptual inputs explicitly documented',pre.neural_all_zero_drops==[name for i,name in enumerate(pre.full_feature_names) if i not in expected_indices])
    train_X=pre.transform(train)
    check('every exported neural input activated during training',np.any(train_X!=0,axis=0).all())
    check('projected training matrix exactly follows learned projection',np.array_equal(train_X,full[:,expected_indices]))
    training_states=pre._category_frame(train)
    for field in pre.categorical:
        states=training_states[field]
        check('categorical support derived only from pooled training states '+field,
              pre.category_training_support[field]==set(states))
    occupancy_indices=[i for i,name in enumerate(pre.feature_names) if name.startswith('occupancy_group_')]
    # Test all official codes on identical structure/coverage covariates. Codes
    # 14 and 4 must differ; subtracting ten would fail this semantic check.
    codes=sorted(RESIDENTIAL_OCCUPANCY_CODES|NONRESIDENTIAL_OCCUPANCY_CODES,key=int)
    probe=pd.concat([train.iloc[:1].copy() for _ in codes],ignore_index=True)
    probe['occupancyType']=codes
    probe['occupancy_group']=probe.occupancyType.map(expected_common_occupancy)
    probe_X=pre.transform(probe)
    check('all official occupancy codes use trained common-group states',
          pre._category_frame(probe).occupancy_group.equals(probe.occupancy_group))
    check('all official occupancy codes activate exactly one trained common input',
          np.all(probe_X[:,occupancy_indices].sum(axis=1)==1))
    residential=probe_X[codes.index('1'),occupancy_indices]
    nonresidential=probe_X[codes.index('4'),occupancy_indices]
    check('residential and nonresidential groups are distinct predictive inputs',not np.array_equal(residential,nonresidential))
    check('mobile-home code14 is residential not legacy code4',
          np.array_equal(probe_X[codes.index('14'),occupancy_indices],residential))
    check('new nonresidential code18 retains trained nonresidential contribution',
          np.array_equal(probe_X[codes.index('18'),occupancy_indices],nonresidential))
    # Diagnostics must describe both supported and unsupported states outside X.
    for split in ['train','validation','test']:
        part=cohort.loc[cohort.split.eq(split)]
        diagnostics=pre.categorical_diagnostics(part)
        check(split+' categorical diagnostics have one row per input category',len(diagnostics)==len(part)*len(pre.config['categorical_features']))
        matrix=pre.transform(part)
        for field in pre.config['categorical_features']:
            field_rows=diagnostics.loc[diagnostics.field.eq(field)]
            check(split+' diagnostic ID order '+field,field_rows.id.tolist()==part.id.tolist())
            active=np.sum(matrix[:,[i for i,name in enumerate(pre.feature_names) if name.startswith(field+'_')]],axis=1)
            supported=field_rows.state_supported_in_training.to_numpy(dtype=bool)
            check(split+' supported category activates trained input '+field,np.all(active[supported]==1))
            check(split+' unsupported category deterministically has zero predictive block '+field,np.all(active[~supported]==0))
    return checks


def verify_age_display(root,train):
    """Check the rows actually sent to the plotted age display, including sparse bins."""
    display=pd.read_csv(Path(root)/'tables/age_plot_display.csv')
    if int(display.n.sum())!=len(train):raise AssertionError('Plotted age categories do not reconcile to every training record')
    if not display.is_displayed.all():raise AssertionError('A saved age category was hidden from the plot')
    oldest=display.loc[display.lower_age.eq(120)&display.upper_age.eq(200)]
    expected=int(train.building_age.between(120,200,inclusive='both').sum())
    if len(oldest)!=1 or int(oldest.n.iloc[0])!=expected:raise AssertionError('Oldest 120–200 age category is missing or wrong')
    if expected<30 and expected>0 and not oldest.display_type.iloc[0].startswith('count only'):
        raise AssertionError('Sparse oldest group must show count without a detailed severity interval')
    missing=display.loc[display.age_band.eq('Missing'),'n']
    if len(missing)!=1 or int(missing.iloc[0])!=int(train.building_age.isna().sum()):
        raise AssertionError('Missing-age records absent from plotted age reconciliation')
    return {'all plotted age categories reconcile to training cohort':'PASS',
            'oldest 120–200 age category explicitly displayed':'PASS',
            'missing-age plot category reconciles':'PASS'}


def verify_payment_availability(root,cohort):
    """Independently verify training administrative evidence without imputing targets."""
    root=Path(root); universe=pd.read_parquet(root/'data/processed/audited_universe.parquet')
    original=pd.read_parquet(root/'data/raw/claims.parquet',columns=['id','amountPaidOnBuildingClaim'])
    if not np.array_equal(universe.id.to_numpy(),original.id.to_numpy()):
        raise AssertionError('Audited universe no longer preserves original record order')
    if not np.array_equal(universe.amountPaidOnBuildingClaim.to_numpy(),original.amountPaidOnBuildingClaim.to_numpy(),equal_nan=True):
        raise AssertionError('Missing/observed gross building payments changed during administrative audit')
    train=universe.loc[universe.split.eq('train')]
    amount=pd.to_numeric(train.amountPaidOnBuildingClaim,errors='coerce');finite=amount.notna()&np.isfinite(amount)
    reasons=train.nonPaymentReasonBuilding.astype('string').str.strip().replace('',pd.NA)
    present=reasons.notna()
    states={'missing':amount.isna(),'observed_zero':finite&amount.eq(0),
            'observed_negative':finite&amount.lt(0),'observed_positive':finite&amount.gt(0),
            'observed_nonfinite':amount.notna()&~np.isfinite(amount),'observed_finite':finite,
            'all_source_records':pd.Series(True,index=train.index)}
    saved=pd.read_csv(root/'tables/payment_availability_training.csv').set_index('payment_state')
    for name,mask in states.items():
        row=saved.loc[name];n=int(mask.sum());reason_n=int((mask&present).sum())
        if int(row.records)!=n or int(row.nonpayment_reason_present_n)!=reason_n:
            raise AssertionError('Training payment availability/reason counts do not reconcile: '+name)
        expected=reason_n/n if n else np.nan
        if not np.isclose(row.nonpayment_reason_present_fraction,expected,equal_nan=True):
            raise AssertionError('Training payment reason fraction has wrong denominator: '+name)
    for field,filename in [('yearOfLoss','payment_missingness_by_year.csv'),('occupancyType','payment_missingness_by_occupancy.csv'),('countyCode','payment_missingness_by_county.csv')]:
        table=pd.read_csv(root/'tables'/filename)
        if int(table.source_records.sum())!=len(train) or int(table.missing_payment_records.sum())!=int(amount.isna().sum()):
            raise AssertionError('Training availability subgroup does not reconcile: '+field)
    positive=train.loc[finite&amount.gt(0)]
    if not set(positive.id)==set(cohort.loc[cohort.split.eq('train'),'id']):
        # Boundary embargo can legitimately restrict eligibility; the frozen
        # study has none, and its correction baseline establishes this case.
        baseline=root/'provenance/integrity_correction_baseline.json'
        if baseline.exists() and json.loads(baseline.read_text())['cohort_before']['boundary_event_embargo_records']==0:
            raise AssertionError('Administrative metadata changed the positive-payment training cohort')
    return {'gross payment source states preserved without imputation':'PASS',
            'training payment administrative pattern independently reconciled':'PASS',
            'training availability subgroup counts reconcile':'PASS'}


def correction_baseline_checks(root,cohort,checks):
    """Require identity/target preservation when revising feature semantics."""
    import hashlib
    root=Path(root); path=root/'provenance/integrity_correction_baseline.json'
    if not path.exists():return
    baseline=json.loads(path.read_text())
    for split in ['train','validation','test']:
        for prefix in ['id','y']:
            relative=f'data/processed/{prefix}_{split}.npy'
            if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=baseline['files'][relative]:
                raise AssertionError('Correction changed retained IDs/targets '+relative)
            checks['integrity correction preserves original '+relative]='PASS'
    if hashlib.sha256((root/'data/raw/claims.parquet').read_bytes()).hexdigest()!=baseline['raw_claims_sha256']:
        raise AssertionError('Correction changed immutable raw claims')
    checks['integrity correction preserves immutable raw claims']='PASS'
    prior=baseline['cohort_before']; counts=cohort.split.value_counts().to_dict()
    if len(cohort)!=prior['retained'] or counts!=prior['splits']:
        raise AssertionError('Semantic correction changed cohort membership or date splits')
    checks['integrity correction preserves cohort size and split counts']='PASS'


def verify_outputs(root,cohort,pre):
    root=Path(root); checks={}
    def check(name,condition):
        if not bool(condition): raise AssertionError(name)
        checks[name]='PASS'
    manifest=json.loads((root/'provenance/manifest.json').read_text())
    flow=pd.read_csv(root/'tables/cohort_flow.csv')
    check('complete source count reconciled',manifest['count_start']==manifest['count_end']==manifest['records'])
    check('exclusions reconcile',int(flow.excluded.sum())+len(cohort)==manifest['records'])
    check('unique retained claim record IDs',cohort.id.is_unique)
    check('Florida fixed loss dates',cohort.state.eq('FL').all() and cohort.dateOfLoss.between('2000-01-01','2023-12-31 23:59:59').all())
    check('finite positive primary target',np.isfinite(cohort.target_2025).all() and cohort.target_2025.gt(0).all())
    check('CPI arithmetic',np.allclose(cohort.target_2025,cohort.amountPaidOnBuildingClaim*cohort.inflation_factor))
    valid_coverage=pd.to_numeric(cohort.totalBuildingInsuranceCoverage,errors='coerce').where(lambda x:x.ge(0)&np.isfinite(x))
    check('coverage CPI arithmetic',np.allclose(cohort.coverage_2025,valid_coverage*cohort.inflation_factor,equal_nan=True))
    ids={s:set(cohort.loc[cohort.split.eq(s),'id']) for s in ['train','validation','test']}
    check('disjoint split claim IDs',not(ids['train']&ids['validation'] or ids['train']&ids['test'] or ids['validation']&ids['test']))
    check('chronological windows',cohort.loc[cohort.split.eq('train'),'loss_year'].le(2018).all() and cohort.loc[cohort.split.eq('validation'),'loss_year'].between(2019,2020).all() and cohort.loc[cohort.split.eq('test'),'loss_year'].between(2021,2023).all())
    allowed=set(json.loads((root/'config.json').read_text())['numeric_features']+json.loads((root/'config.json').read_text())['categorical_features'])
    check('explicit leakage-free raw allowlist',set(pre.numeric+pre.categorical)<=allowed and not any(re.search(r'paid|payment|recovery|damage|depth|duration|settlement|target|(^id$)',c,re.I) for c in pre.numeric+pre.categorical))
    train=cohort.loc[cohort.split.eq('train')]
    from .preprocess import numeric_frame
    training_numeric=numeric_frame(train,pre.numeric)
    check('train-only median fitting',np.allclose(pre.medians,training_numeric.median(),equal_nan=True))
    if pre.numeric:
        imputed=training_numeric.fillna(pre.medians)
        check('train-only scale mean fitting',np.allclose(pre.scaler.mean_,imputed.mean().to_numpy()))
        expected_scales=imputed.std(ddof=0).replace(0,1).to_numpy()
        check('train-only scale standard deviation fitting',np.allclose(pre.scaler.scale_,expected_scales))
    from .preprocess import canonical
    for field in pre.categorical:
        states=get_feature_series(train,field).map(lambda x:canonical(x,field));counts=states.value_counts()
        check('train-only observed category vocabulary '+field,pre.seen[field]==set(states))
        protected={'__MISSING__','__UNKNOWN_DOCUMENTATION__','True','False','0'}
        if field=='occupancy_group':protected|={'residential','nonresidential'}
        rare=set(counts[(counts<pre.config['rare_min_count'])&~counts.index.isin(protected)].index)
        check('train-only rare pooling '+field,pre.rare[field]==rare)
    import hashlib
    check('preprocessor fitting ID hash',pre.fit_ids_hash==hashlib.sha256(','.join(train.id.astype(str)).encode()).hexdigest())
    probe=train.iloc[:1].copy()
    if pre.numeric: probe.loc[:,pre.numeric[0]]=np.nan
    # The common semantic feature deliberately reconciles valid cross-era codes.
    # Truly unsupported categorical states are diagnosed and have zero blocks.
    probe['occupancyType']=99
    probe['occupancy_group']=DOCUMENTATION_UNKNOWN
    if pre.categorical:
        check('unsupported occupancy remains explicit outside X',
              pre.categorical_diagnostics(probe).loc[lambda frame:frame.field.eq('occupancy_group'),'canonical_state'].iloc[0]==DOCUMENTATION_UNKNOWN)
    checks.update(verify_categorical_semantics(cohort,pre))
    check('missing numeric and unseen transform finite',np.isfinite(pre.transform(probe)).all())
    for split in ['train','validation','test']:
        X=np.load(root/f'data/processed/X_{split}.npy',mmap_mode='r'); y=np.load(root/f'data/processed/y_{split}.npy',mmap_mode='r')
        part=cohort.loc[cohort.split.eq(split)]
        check(split+' saved IDs preserve row order',np.array_equal(np.load(root/f'data/processed/id_{split}.npy'),part.id.to_numpy()))
        check(split+' saved target integrity',np.array_equal(y,part.target_2025.to_numpy()))
        regenerated=pre.transform(part)
        check(split+' saved neural matrix matches fitted transform',np.array_equal(X,regenerated))
        check(split+' classical column order matches documented projection',np.array_equal(np.load(root/f'data/processed/X_classical_{split}.npy'),regenerated[:,pre.classical_indices]))
        check(split+' stable finite float32 input',X.shape==(len(ids[split]),len(pre.feature_names)) and X.dtype==np.float32 and np.isfinite(X).all() and y.shape==(len(ids[split]),))
    correction_baseline_checks(root,cohort,checks)
    design=np.load(root/'data/processed/X_classical_train.npy').astype(np.float64)
    gram=np.empty((design.shape[1]+1,design.shape[1]+1));gram[0,0]=len(design);gram[0,1:]=design.sum(axis=0);gram[1:,0]=gram[0,1:];gram[1:,1:]=design.T@design
    eigenvalues=np.linalg.eigvalsh(gram); tolerance=np.finfo(float).eps*max(len(design),len(gram))*eigenvalues[-1]
    rank=int((eigenvalues>tolerance).sum());condition=float(np.sqrt(eigenvalues[-1]/eigenvalues[0])) if eigenvalues[0]>tolerance else float('inf')
    pd.DataFrame([{'training_records':len(design),'classical_columns':design.shape[1],'columns_with_intercept':len(gram),'rank_with_intercept':rank,'rank_tolerance_eigenvalue':tolerance,'condition_number_with_intercept':condition,'method':'float64 training design Gram eigenvalues; no prediction model fitted'}]).to_csv(root/'tables/classical_design_audit.csv',index=False)
    check('classical design full rank with intercept',rank==len(gram))
    monthly=pd.read_csv(root/'tables/monthly_panel.csv')
    datecol=next(c for c in ['month','loss_month','date'] if c in monthly)
    dates=pd.to_datetime(monthly[datecol])
    check('regular 228-month training index',len(monthly)==228 and dates.equals(pd.Series(pd.date_range('2000-01-01','2018-12-01',freq='MS'),name=dates.name)))
    check('monthly no held-out dates',dates.max()<pd.Timestamp('2019-01-01'))
    checks.update(verify_age_display(root,train))
    checks.update(verify_payment_availability(root,cohort))
    for col in ['eventDesignationNumber','ficoNumber']:
        g=cohort.loc[cohort[col].notna()&~cohort[col].astype(str).isin(['','0','0.0'])].groupby(col).split.nunique()
        check('verified event boundary separation '+col,g.le(1).all())
    check('temporal target summaries excluded from X',not any('moving' in c or 'stl' in c or 'trend' in c or 'monthly' in c for c in pre.numeric+pre.categorical))
    checks['repeated-property independence']='LIMITATION: public record ID is not a property ID'
    checks['point-in-time feature history']='LIMITATION: retrospective extract only'
    (root/'tables/verification.json').write_text(json.dumps(checks,indent=2))
    return checks
