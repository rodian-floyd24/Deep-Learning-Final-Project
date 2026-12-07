"""Training-only descriptive analysis for Florida NFIP positive-payment severity.

No model is fitted here. All target summaries, plot selections and temporal
transformations are computed within the fixed 2000–2018 training period.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import warnings
import textwrap
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.tsa.stattools import acf
from .preprocess import CODE_MAPS, canonical

SEED = 42
TRAIN_START = '2000-01-01'
TRAIN_END = '2018-12-31'
MIN_GROUP = 30
COLORS = ['#166c80', '#df8c3a', '#54725a', '#a35e73', '#727d9c', '#8d795a']
CATEGORIES = ['occupancy_group', 'occupancyType', 'ratedFloodZone', 'countyCode',
              'numberOfFloorsInTheInsuredBuilding', 'elevatedBuildingIndicator',
              'basementEnclosureCrawlspaceType', 'postFIRMConstructionIndicator',
              'preFirmIndicator', 'foundationType']
LABELS = {'occupancy_group':'Common occupancy group', 'occupancyType': 'Raw occupancy code (audit)', 'ratedFloodZone': 'Rated flood zone',
          'countyCode': 'County', 'numberOfFloorsInTheInsuredBuilding': 'Floors code',
          'elevatedBuildingIndicator': 'Elevated building',
          'basementEnclosureCrawlspaceType': 'Basement / enclosure code',
          'postFIRMConstructionIndicator': 'Post-FIRM code',
          'preFirmIndicator': 'Pre-FIRM code', 'foundationType': 'Foundation code',
          'coverage_2025': 'Building coverage (2025 dollars)',
          'building_age': 'Building age at loss (years)',
          'target_2025': 'Positive building payment (2025 dollars)'}


def _num(series):
    return pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)


def _category(series):
    """Preserve explicit unknown / not-applicable labels; do not merge with NA."""
    return series.astype('string').fillna('__MISSING__').replace('', '__MISSING__')


def _decode_label(value, field, labels=None):
    text = str(value)
    if text == '__MISSING__':
        return 'Missing'
    if canonical(value, field) == '__UNKNOWN_DOCUMENTATION__':
        return 'Undefined code: ' + text
    if field == 'ratedFloodZone':
        from .preprocess import zone_label
        return zone_label(value)
    mapping = labels if labels is not None else CODE_MAPS.get(field, {})
    return mapping.get(text.removesuffix('.0'), text)



def categorical_display_counts(series, field, maximum_substantive=8):
    """Display common published levels without hiding missing/undefined states.

    Pooling here is a disclosed plotting convenience, not a modeling vocabulary.
    Missing and any documented-code uncertainty are always shown separately.
    """
    counts = _category(series).value_counts(dropna=False)
    exceptional = [v for v in counts.index if v == '__MISSING__' or
                   canonical(v, field) == '__UNKNOWN_DOCUMENTATION__']
    substantive = counts.drop(index=exceptional)
    top = substantive.head(maximum_substantive).copy()
    remainder = substantive.iloc[maximum_substantive:]
    if len(remainder):
        top.loc['Other documented codes (display only)'] = int(remainder.sum())
    for value in exceptional:
        top.loc[value] = counts.loc[value]
    assert int(top.sum()) == len(series)
    return top


def coverage_transform_evidence(series):
    """Full-training support for scale compression, without selecting on Y."""
    coverage = _num(series)
    known = coverage[coverage.ge(0)]
    log = np.log1p(known)
    return {'field':'coverage_2025','unit':'2025 USD','denominator_training_records':len(series),
            'observed_nonnegative_n':len(known),'missing_or_invalid_n':int(len(series)-len(known)),
            'observed_zero_n':int(known.eq(0).sum()),'raw_skewness':float(known.skew()),
            'log1p_skewness':float(log.skew()),'median':float(known.median()),
            'p95':float(known.quantile(.95)),'p99':float(known.quantile(.99)),
            'maximum':float(known.max()),'choice':'predeclared log1p scale compression; not target-driven selection'}



def extreme_payment_review(train, largest_n=20):
    """Retain training extremes and coverage flags with interpretation context.

    Review flags do not certify a claim as valid/invalid and do not alter the
    cohort. The source identifiers are record IDs, not property identifiers.
    """
    if 'split' in train: assert train['split'].eq('train').all()
    pay=_num(train.amountPaidOnBuildingClaim)
    coverage=_num(train.totalBuildingInsuranceCoverage)
    above=pay.gt(coverage)&coverage.notna()
    top_ids=set(train.nlargest(min(largest_n,len(train)),'target_2025').id)
    review=train.loc[train.id.isin(top_ids)|above].copy()
    fields=[c for c in ['id','dateOfLoss','split','occupancyType','policyCount','numberOfUnits',
        'condominiumCoverageTypeCode','amountPaidOnBuildingClaim','target_2025',
        'totalBuildingInsuranceCoverage','coverage_2025','inflation_factor'] if c in review]
    flags=[c for c in train if c.endswith('_invalid') or c in ['construction_after_loss',
        'age_uncertain_gt200','construction_january1','coverage_zero','payment_exceeds_coverage']]
    review=review[fields+[c for c in flags if c not in fields]].copy()
    review['occupancy_label']=review.occupancyType.map(lambda v:_decode_label(v,'occupancyType'))
    review['payment_to_coverage_ratio']=_num(review.amountPaidOnBuildingClaim).div(
        _num(review.totalBuildingInsuranceCoverage).where(_num(review.totalBuildingInsuranceCoverage).gt(0)))
    review['top20_training_payment']=review.id.isin(top_ids)
    review['observed_payment_above_recorded_coverage']=pay.loc[review.index].gt(coverage.loc[review.index])&coverage.loc[review.index].notna()
    review['review_reason']=np.select(
        [review.top20_training_payment & review.observed_payment_above_recorded_coverage,
         review.top20_training_payment],
        ['top20 training payment; payment above recorded coverage','top20 training payment'],
        default='payment above recorded coverage')
    review['decision']='Retained. Review context only; amount alone does not establish validity or ultimate settlement.'
    review=review.sort_values('target_2025',ascending=False)
    maximum=review.iloc[0].to_dict()
    maximum={k:(None if pd.isna(v) else v) for k,v in maximum.items()}
    return review,maximum

def _dates(series):
    return pd.to_datetime(series, errors='coerce', utc=True, format='mixed').dt.tz_localize(None)


def centered_2_by_12(series: pd.Series) -> pd.Series:
    """Centered even-period smoother: weights [1/24, 1/12 x 11, 1/24].

    Output at t uses t-6,...,t+6; six endpoints on each side remain undefined.
    This is the average of the two half-month-centered 12-month means.
    """
    weights = np.r_[0.5, np.ones(11), 0.5] / 12
    return series.rolling(13, center=True, min_periods=13).apply(
        lambda values: float(np.dot(values, weights)), raw=True)


def _payment_states(series):
    numeric = pd.to_numeric(series, errors='coerce')
    return pd.DataFrame({'payment_missing': series.isna() | (numeric.isna()),
                         'payment_nonfinite': numeric.notna() & ~np.isfinite(numeric),
                         'payment_zero': numeric.eq(0),
                         'payment_negative': numeric.lt(0) & np.isfinite(numeric),
                         'payment_positive': numeric.gt(0) & np.isfinite(numeric),
                         'payment_observed_finite': numeric.notna() & np.isfinite(numeric)})


def _reason_codes(series):
    """Preserve source reason codes, with an explicit absence state."""
    result=series.astype('string').str.strip().replace('',pd.NA)
    # Administrative strings normally have two digits; handle faithful numeric
    # exports without assigning a new substantive meaning to an undefined code.
    result=result.str.replace(r'\.0$', '', regex=True)
    numeric=result.str.fullmatch(r'\d{1,2}',na=False)
    return result.mask(numeric,result.str.zfill(2))


def nonpayment_reason_definitions(dictionary):
    """Extract actual code meanings from FEMA's cached field definition."""
    rows=dictionary if isinstance(dictionary,list) else list(dictionary.values())
    item=next((row for row in rows if row.get('name',row.get('Name'))=='nonPaymentReasonBuilding'),None)
    if item is None: raise ValueError('Official nonPaymentReasonBuilding definition is required')
    description=item.get('description',item.get('Description',''))
    meanings={code:text.strip().rstrip(';') for code,text in re.findall(r'^\s*(\d{2})\s*:\s*([^;\n]+)',description,re.M)}
    if not meanings:raise ValueError('No reason codes could be parsed from the official definition')
    return meanings


def payment_availability_audit(universe,dictionary,county_names=None):
    """Training-source administrative pattern; never infer or impute a target.

    Comparisons use all published training records, before positive-payment
    filtering. Only counts/availability and administrative codes are compared.
    The positive/zero/negative amounts retain their own source-state meanings.
    """
    required=['dateOfLoss','amountPaidOnBuildingClaim','nonPaymentReasonBuilding',
        'netBuildingPaymentAmount','amountPaidOnContentsClaim',
        'amountPaidOnIncreasedCostOfComplianceClaim','mostRecentPaymentDate',
        'totalBuildingInsuranceCoverage','occupancyType','countyCode']
    missing=[field for field in required if field not in universe]
    if missing:raise ValueError('Training payment audit missing source fields: '+','.join(missing))
    dates=_dates(universe.dateOfLoss)
    assert dates.between(TRAIN_START,pd.Timestamp('2019-01-01'),inclusive='left').all(), 'Payment administrative audit is training-only'
    amount=pd.to_numeric(universe.amountPaidOnBuildingClaim,errors='coerce')
    finite=amount.notna()&np.isfinite(amount)
    reason=_reason_codes(universe.nonPaymentReasonBuilding)
    present=reason.notna()
    meanings=nonpayment_reason_definitions(dictionary)
    masks={'missing':amount.isna(),'observed_zero':finite&amount.eq(0),
        'observed_negative':finite&amount.lt(0),'observed_positive':finite&amount.gt(0),
        'observed_nonfinite':amount.notna()&~np.isfinite(amount),'observed_finite':finite,
        'all_source_records':pd.Series(True,index=universe.index)}
    n=len(universe);records=[]
    for name,mask in masks.items():
        group=universe.loc[mask];denom=len(group)
        row={'payment_state':name,'records':denom,'denominator_training_source_records':n,
            'share_training_source_records':denom/n if n else np.nan,
            'nonpayment_reason_present_n':int((present&mask).sum()),
            'nonpayment_reason_present_fraction':float(present.loc[mask].mean()) if denom else np.nan,
            'nonpayment_reason_undefined_n':int((present&mask&~reason.isin(meanings)).sum()),
            'net_building_payment_zero_n':int(_num(group.netBuildingPaymentAmount).eq(0).sum()),
            'contents_payment_missing_n':int(group.amountPaidOnContentsClaim.isna().sum()),
            'icc_payment_missing_n':int(group.amountPaidOnIncreasedCostOfComplianceClaim.isna().sum()),
            'most_recent_payment_date_missing_n':int((group.mostRecentPaymentDate.isna()|group.mostRecentPaymentDate.astype('string').str.strip().eq('').fillna(False)).sum()),
            'building_coverage_zero_n':int(_num(group.totalBuildingInsuranceCoverage).eq(0).sum()),
            'building_coverage_positive_n':int(_num(group.totalBuildingInsuranceCoverage).gt(0).sum()),
            'cohort':'all published training-period source records; before positive-payment selection',
            'interpretation':'Administrative availability comparison only; no missing payment is converted to zero'}
        records.append(row)
    availability=pd.DataFrame(records)
    assert int(availability.loc[availability.payment_state.isin(['missing','observed_zero','observed_negative','observed_positive','observed_nonfinite']),'records'].sum())==n
    # Complete coded distributions, not merely a top-five illustration.
    reason_rows=[]
    for code,count in reason.loc[amount.isna()].value_counts(dropna=False).items():
        absent=pd.isna(code)
        value='__MISSING__' if absent else str(code)
        reason_rows.append({'reason_code':value,'official_meaning':'No nonpayment reason reported' if absent else meanings.get(value,'Not defined by cached official dictionary'),
            'missing_payment_records':int(count),'denominator_missing_payments':int(amount.isna().sum()),
            'share_missing_payments':count/amount.isna().sum() if amount.isna().any() else np.nan,
            'source_reference':'FEMA NFIP v3 dictionary; nonPaymentReasonBuilding',
            'documented_code':not absent and value in meanings})
    reasons=pd.DataFrame(reason_rows)
    year=dates.dt.year
    subgroup_tables={}
    for field,groups in [('loss_year',year),('occupancyType',_category(universe.occupancyType)),('countyCode',_category(universe.countyCode))]:
        frame=pd.DataFrame({'group':groups,'missing_amount':amount.isna(),'observed_finite_amount':finite,
                            'nonpayment_reason_present':present,'reason_among_missing':present&amount.isna()})
        grouped=frame.groupby('group',dropna=False).agg(source_records=('missing_amount','size'),
            missing_payment_records=('missing_amount','sum'),observed_finite_payment_records=('observed_finite_amount','sum'),
            reason_present_records=('nonpayment_reason_present','sum'),reason_among_missing_records=('reason_among_missing','sum')).reset_index().rename(columns={'group':field})
        grouped['missing_payment_fraction']=grouped.missing_payment_records/grouped.source_records
        grouped['reason_present_fraction_of_missing']=grouped.reason_among_missing_records/grouped.missing_payment_records.replace(0,np.nan)
        grouped['cohort']='all published training source records, before positive-payment filtering'
        if field=='countyCode': grouped['county_name']=grouped[field].map(county_names or {}).fillna(grouped[field])
        if field=='occupancyType': grouped['occupancy_label']=grouped[field].map(lambda value:_decode_label(value,'occupancyType'))
        assert int(grouped.source_records.sum())==n and int(grouped.missing_payment_records.sum())==int(amount.isna().sum())
        subgroup_tables[field]=grouped
    lookup=availability.set_index('payment_state')
    missing_row=lookup.loc['missing'];observed_row=lookup.loc['observed_finite']
    summary={'source_n':n,'missing_n':int(missing_row.records),'missing_fraction':float(missing_row.share_training_source_records),
        'missing_reason_present_n':int(missing_row.nonpayment_reason_present_n),'missing_reason_present_fraction':float(missing_row.nonpayment_reason_present_fraction),
        'observed_finite_n':int(observed_row.records),'observed_reason_present_n':int(observed_row.nonpayment_reason_present_n),
        'observed_reason_present_fraction':float(observed_row.nonpayment_reason_present_fraction),
        'missing_net_building_zero_n':int(missing_row.net_building_payment_zero_n),
        'missing_contents_payment_n':int(missing_row.contents_payment_missing_n),'missing_icc_payment_n':int(missing_row.icc_payment_missing_n),
        'missing_most_recent_payment_date_n':int(missing_row.most_recent_payment_date_missing_n),
        'missing_positive_coverage_n':int(missing_row.building_coverage_positive_n),'missing_zero_coverage_n':int(missing_row.building_coverage_zero_n),
        'positive_with_reason_n':int(lookup.loc['observed_positive','nonpayment_reason_present_n']),
        'scope':'training source universe; no held-out outcome distributions or associations',
        'interpretation':'Substantial evidence of administratively differentiated missingness/closure without payment; not a random sample of unobserved positive losses, not an instruction to impute missing gross payments as zero'}
    return availability,reasons,subgroup_tables,summary


def age_relationship_summary(train):
    """All age bins reconcile to the full training cohort, including sparse ages."""
    if 'split' in train:assert train.split.eq('train').all()
    ages=_num(train.building_age)
    assert ages.dropna().between(0,200).all(), 'Cohort age cleaning must precede age EDA'
    edges=[0,10,20,30,40,60,80,120,np.nextafter(200.,np.inf)]
    labels=['0–<10','10–<20','20–<30','30–<40','40–<60','60–<80','80–<120','120–200']
    groups=pd.cut(ages,bins=edges,right=False,labels=labels)
    result=train.assign(age_band=groups).groupby('age_band',observed=False).target_2025.agg(
        n='size',median='median',q25=lambda values:values.quantile(.25),q75=lambda values:values.quantile(.75)).reset_index()
    result['age_band']=result.age_band.astype(str)
    unknown=ages.isna();result=pd.concat([result,pd.DataFrame([{'age_band':'Missing','n':int(unknown.sum()),
        'median':train.loc[unknown,'target_2025'].median(),'q25':train.loc[unknown,'target_2025'].quantile(.25),
        'q75':train.loc[unknown,'target_2025'].quantile(.75)}])],ignore_index=True)
    result['lower_age']=[0,10,20,30,40,60,80,120,np.nan]
    result['upper_age']=[10,20,30,40,60,80,120,200,np.nan]
    result['is_displayed']=True
    result['denominator_training_claims']=len(train)
    result['eligible_detailed_comparison_n30']=result.n.ge(MIN_GROUP)
    result['display_policy']=np.where(result.eligible_detailed_comparison_n30,'median and empirical IQR','count only; sparse group, no detailed severity interval')
    assert int(result.n.sum())==len(train)
    return result


def make_monthly_panel(raw_train, train, source_complete):
    """Loss-month panel with explicit denominator and observed-total semantics."""
    index = pd.date_range('2000-01-01', '2018-12-01', freq='MS', name='loss_month')
    universe = raw_train.copy()
    universe['_month'] = universe['dateOfLoss'].dt.to_period('M').dt.to_timestamp()
    state = _payment_states(universe['amountPaidOnBuildingClaim'])
    universe = pd.concat([universe, state], axis=1)
    universe['_nominal_positive'] = _num(universe['amountPaidOnBuildingClaim']).where(state.payment_positive)
    if 'inflation_factor' in universe:
        universe['_real_positive'] = universe['_nominal_positive'] * _num(universe['inflation_factor'])
    elif 'cpi_factor' in universe:
        universe['_real_positive'] = universe['_nominal_positive'] * _num(universe['cpi_factor'])
    else:
        # Derive the year-specific factor from the processed cohort only. Every
        # year must have exactly one documented factor before using this map.
        ratio = train[['loss_year', 'cpi_factor']].drop_duplicates()
        if ratio.groupby('loss_year').size().max() != 1:
            raise ValueError('CPI factor must be unique for every loss year')
        mapping = ratio.set_index('loss_year')['cpi_factor']
        factors = universe['dateOfLoss'].dt.year.map(mapping)
        universe['_real_positive'] = universe['_nominal_positive'] * factors
        if (state.payment_positive & factors.isna()).any():
            raise ValueError('An observed positive monthly payment has no CPI factor')
    group = universe.groupby('_month')
    panel = pd.DataFrame(index=index)
    panel['published_claim_records'] = group.size().reindex(index)
    count_cols = ['payment_missing', 'payment_nonfinite', 'payment_zero',
                  'payment_negative', 'payment_positive', 'payment_observed_finite']
    for col in count_cols:
        panel[col + '_records'] = group[col].sum().reindex(index)
    if source_complete:
        cols = ['published_claim_records'] + [c + '_records' for c in count_cols]
        panel[cols] = panel[cols].fillna(0).astype('int64')
    panel['sum_observed_positive_nominal'] = group['_nominal_positive'].sum(min_count=1).reindex(index)
    panel['sum_observed_positive_2025'] = group['_real_positive'].sum(min_count=1).reindex(index)
    # A known empty universe month is zero. A month with observed finite values
    # but no observed positive value has an observed-positive subtotal of zero.
    # Entirely unknown payments remain NaN and are never manufactured as zeros.
    zero_positive_known = panel.payment_positive_records.eq(0) & (
        panel.payment_observed_finite_records.gt(0) |
        (panel.published_claim_records.eq(0) & source_complete))
    panel.loc[zero_positive_known, ['sum_observed_positive_nominal',
                                   'sum_observed_positive_2025']] = 0
    positive = universe.loc[state.payment_positive]
    pgroup = positive.groupby('_month')
    panel['mean_positive_nominal'] = pgroup['_nominal_positive'].mean().reindex(index)
    panel['median_positive_nominal'] = pgroup['_nominal_positive'].median().reindex(index)
    panel['mean_positive_2025'] = pgroup['_real_positive'].mean().reindex(index)
    panel['median_positive_2025'] = pgroup['_real_positive'].median().reindex(index)
    panel['n_contributing_mean_positive'] = panel.payment_positive_records
    panel['n_contributing_median_positive'] = panel.payment_positive_records
    panel['target_missing_fraction'] = panel.payment_missing_records.div(panel.published_claim_records.replace(0, np.nan))
    panel['all_published_payments_observed_finite'] = (
        panel.payment_observed_finite_records.eq(panel.published_claim_records)
        & panel.published_claim_records.notna())
    panel['observed_total_is_partial'] = (
        panel.payment_observed_finite_records.gt(0)
        & panel.payment_observed_finite_records.lt(panel.published_claim_records))
    panel['observed_positive_total_status'] = np.select(
        [panel.published_claim_records.eq(0) & bool(source_complete),
         panel.published_claim_records.isna(),
         panel.payment_observed_finite_records.eq(0),
         panel.observed_total_is_partial],
        ['verified empty source month', 'unknown source completeness',
         'no finite observed payments', 'partial observed-payment subtotal'],
        default='all published payments observed finite')
    panel['source_universe_complete'] = bool(source_complete)
    ct = train.groupby(train['dateOfLoss'].dt.to_period('M').dt.to_timestamp()).size()
    panel['retained_model_cohort_records'] = ct.reindex(index, fill_value=0)
    panel['count_centered_2_by_12'] = centered_2_by_12(panel.published_claim_records)
    panel['count_trailing_12'] = panel.published_claim_records.rolling(12, min_periods=12).mean()
    panel['log1p_count'] = np.log1p(panel.published_claim_records)
    panel['log1p_count_first_difference'] = panel.log1p_count.diff()
    return panel



def monthly_series_dictionary():
    """Machine-readable units/cohorts make every monthly denominator explicit."""
    rows=[]
    def add(field, unit, cohort, denominator, unknown_rule, information_set='training loss months only'):
        rows.append({'field':field,'unit':unit,'cohort':cohort,'denominator_or_contributing_n':denominator,
                     'missing_or_zero_rule':unknown_rule,'information_set':information_set})
    universe='All published Florida records with loss dates 2000–2018; before positive-payment eligibility'
    positive='Finite observed strictly positive building payments in the published training-period source universe'
    add('published_claim_records','record count',universe,'number of published record IDs','0 only for a verified complete empty source month; otherwise unknown')
    for state in ['missing','nonfinite','zero','negative','positive','observed_finite']:
        add('payment_'+state+'_records','record count',universe,'published_claim_records',
            'Count records in the named mutually exclusive state (observed_finite instead combines zero, negative and positive); empty source month 0 only if complete')
    for price in ['nominal','2025']:
        add('sum_observed_positive_'+price,price+' USD observed subtotal',positive,'payment_positive_records',
            'sum(min_count=1); known no-positive subtotal may be 0, all-unknown payments remain NaN; partial subtotals flagged')
        for statistic in ['mean','median']:
            add(statistic+'_positive_'+price,price+' USD per positive payment',positive,'payment_positive_records',
                'Undefined when no finite strictly positive observed payments; no target imputation')
    for stat in ['mean','median']:
        add('n_contributing_'+stat+'_positive','record count',positive,'payment_positive_records','0 when no observed positives; means/medians then undefined')
    add('target_missing_fraction','fraction',universe,'published_claim_records','Undefined for empty/unknown source month; missing != observed zero')
    for field in ['all_published_payments_observed_finite','observed_total_is_partial','source_universe_complete']:
        add(field,'boolean audit flag',universe,'published_claim_records','Flags describe observability/source status rather than imputing payments')
    add('observed_positive_total_status','categorical audit state',universe,'published_claim_records','Distinguishes verified empty, unknown source, no finite payments, partial subtotal and all observed')
    add('retained_model_cohort_records','record count','Eligible retained positive-payment training cohort after audit/embargo','number of retained training IDs','0 denotes no retained record, not absence of flood exposure')
    add('count_centered_2_by_12','smoothed records per month',universe,'13 support months; 1/24 endpoints and 1/12 interior','6 endpoints each end undefined; no interpolation','ex-post EDA uses t−6 through t+6; never in X')
    add('count_trailing_12','smoothed records per month',universe,'12 support months','first 11 months undefined; unknown source window remains unknown','uses t−11 through t, known after month t; never in X')
    add('log1p_count','log1p record-count units',universe,'published_claim_records','log1p(0)=0 only for known zero counts; unknown remains unknown')
    add('log1p_count_first_difference','difference in log1p count units',universe,'adjacent known monthly counts','first month undefined; unknown adjacent value propagates')
    return pd.DataFrame(rows)


def month_of_year_summary(monthly, universe):
    """Separate equal-month descriptive severity from claim-weighted severity."""
    seasonal=monthly.assign(month=monthly.index.month).groupby('month').agg(
        months_in_index=('published_claim_records','size'),observed_count_months=('published_claim_records','count'),
        mean_published_count=('published_claim_records','mean'),median_published_count=('published_claim_records','median'),
        sum_published_count=('published_claim_records',lambda x:x.sum(min_count=1)),
        positive_payment_records=('payment_positive_records','sum'),
        months_with_positive_severity=('mean_positive_2025','count'),
        median_monthly_mean_positive_2025=('mean_positive_2025','median'),
        mean_monthly_mean_positive_2025=('mean_positive_2025','mean'))
    pooled_positive=universe.loc[_payment_states(universe.amountPaidOnBuildingClaim).payment_positive].copy()
    pooled_positive['_calendar_month']=pooled_positive.dateOfLoss.dt.month
    pooled_positive['_positive_2025']=_num(pooled_positive.amountPaidOnBuildingClaim)*_num(pooled_positive.inflation_factor)
    pooled_by_month=pooled_positive.groupby('_calendar_month')._positive_2025.agg(pooled_mean_positive_2025='mean',pooled_median_positive_2025='median')
    seasonal=seasonal.join(pooled_by_month)
    seasonal['monthly_severity_summary_weighting']='Each loss-year month with observed positive severity has equal weight; pooled columns instead weight claim records'
    assert int(seasonal.positive_payment_records.sum())==int(monthly.payment_positive_records.sum())
    return seasonal

def _summary_by(train, field, labels=None):
    work = train.assign(_group=_category(train[field]))
    result = work.groupby('_group', observed=False)['target_2025'].agg(
        n='size', mean='mean', median='median', q25=lambda x: x.quantile(.25),
        q75=lambda x: x.quantile(.75), nominal_sum=lambda x: float(x.sum()))
    result = result.rename(columns={'nominal_sum': 'sum_2025'})
    result['claim_fraction'] = result.n / len(train)
    result['eligible_detailed_comparison_n30'] = result.n.ge(MIN_GROUP)
    result.index.name = field
    result = result.sort_values('n', ascending=False).reset_index()
    if labels is None:
        labels = CODE_MAPS.get(field, {})
    result['label'] = result[field].map(lambda value: _decode_label(value, field, labels))
    return result


def _county_names(root):
    """Load verified official county reference if supplied by acquisition."""
    result = {}
    for file in [root/'data/raw/florida_counties.csv', root/'data/raw/county_reference.csv',
                 root/'provenance/county_reference.csv', root/'data/raw/counties.csv']:
        if not file.exists():
            continue
        table = pd.read_csv(file, dtype=str)
        code_col = next((c for c in table if c.lower() in ['countycode','county_code','geoid','fips','county_fips','fips_code']), None)
        name_col = next((c for c in table if c.lower() in ['name','county_name','county','countyname']), None)
        if code_col and name_col:
            for code, name in zip(table[code_col], table[name_col]):
                code = str(code).removesuffix('.0').zfill(5)
                result[code] = str(name).removesuffix(' County')
    return result


def run_eda(raw_df: pd.DataFrame, cohort_df: pd.DataFrame, root, source_complete=False) -> dict:
    root = Path(root)
    figures = root/'figures'; tables = root/'tables'
    figures.mkdir(parents=True, exist_ok=True); tables.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
                         'axes.labelsize':10,'figure.titlesize':15,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.prop_cycle':matplotlib.cycler(color=COLORS),
                         'savefig.dpi':180,'figure.facecolor':'white','axes.facecolor':'#fafbfc',
                         'grid.alpha':.2,'axes.grid':True})
    raw = raw_df.copy(); cohort = cohort_df.copy()
    raw['dateOfLoss'] = _dates(raw['dateOfLoss'])
    cohort['dateOfLoss'] = _dates(cohort['dateOfLoss'])
    train = cohort.loc[cohort['split'].eq('train')].copy()
    universe = raw.loc[raw['dateOfLoss'].between(TRAIN_START, pd.Timestamp(TRAIN_END)+pd.Timedelta(days=1), inclusive='left')].copy()
    assert len(train) > 0 and train.dateOfLoss.between(TRAIN_START, pd.Timestamp('2019-01-01'), inclusive='left').all()
    assert train.target_2025.gt(0).all() and np.isfinite(train.target_2025).all()
    assert not train['id'].duplicated().any()
    train['loss_year'] = train.dateOfLoss.dt.year
    universe['loss_year'] = universe.dateOfLoss.dt.year
    train['amountPaidOnBuildingClaim'] = _num(train['amountPaidOnBuildingClaim'])
    y = train.target_2025
    table_paths = []; captions = []; figure_paths = []

    def save_table(frame, filename, index=False):
        path = tables/filename; frame.to_csv(path, index=index)
        table_paths.append(str(path.relative_to(root)))
        return frame

    def save_figure(fig, filename, title, visible, relevance, limitation, implication):
        fig.suptitle(title + f'\nTraining 2000–2018 | source universe n = {len(universe):,} | retained positive cohort n = {len(train):,}', y=1.015)
        fig.tight_layout()
        fig.savefig(figures/filename, bbox_inches='tight')
        plt.close(fig)
        path = str((figures/filename).relative_to(root)); figure_paths.append(path)
        captions.append({'figure':len(captions)+1,'path':path,'title':title,
                         'visible':visible,'prediction_relevance':relevance,
                         'limitation':limitation,'later_modeling_implication':implication})

    quant = y.quantile([.25,.5,.75,.90,.95,.99,.995])
    summary = {'n':len(y), 'mean':y.mean(), 'std':y.std(ddof=1), 'minimum':y.min(),
               'q25':quant.loc[.25], 'median':quant.loc[.5], 'q75':quant.loc[.75],
               'iqr':quant.loc[.75]-quant.loc[.25], 'p90':quant.loc[.90],
               'p95':quant.loc[.95], 'p99':quant.loc[.99], 'p99_5':quant.loc[.995],
               'maximum':y.max(), 'sum_2025':y.sum()}
    save_table(pd.DataFrame([summary]), 'target_summary.csv')
    descending = y.sort_values(ascending=False).to_numpy()
    tails = []
    for proportion in [.01,.05,.1]:
        n = math.ceil(len(y)*proportion)
        tails.append({'requested_top_fraction':proportion,'claim_count':n,
                      'actual_claim_fraction':n/len(y),'dollar_sum_2025':descending[:n].sum(),
                      'share_total_paid_dollars':descending[:n].sum()/y.sum(),
                      'denominator_claims':len(y),'denominator_paid_dollars_2025':y.sum(),
                      'selection':'largest ceil(n*fraction) payments; IDs immaterial for tied dollar amounts'})
    tail = save_table(pd.DataFrame(tails),'tail_concentration.csv')
    extreme_review, maximum_review=extreme_payment_review(train)
    save_table(extreme_review,'extreme_payment_review.csv')
    state = _payment_states(universe.amountPaidOnBuildingClaim)
    dictionary=json.loads((root/'provenance/dictionary.json').read_text())
    availability,reasons,availability_subgroups,admin_summary=payment_availability_audit(universe,dictionary,_county_names(root))
    save_table(availability,'payment_availability_training.csv')
    save_table(reasons,'nonpayment_reason_training.csv')
    for key,filename in [('loss_year','payment_missingness_by_year.csv'),('occupancyType','payment_missingness_by_occupancy.csv'),('countyCode','payment_missingness_by_county.csv')]:
        save_table(availability_subgroups[key],filename)
    admin_summary['positive_retained_with_reason_n']=int(_reason_codes(train.nonPaymentReasonBuilding).notna().sum())
    u = pd.concat([universe, state],axis=1)
    annual_u = u.groupby('loss_year').agg(published_claim_records=('id','size'),
        observed_finite_building_payments=('payment_observed_finite','sum'),
        missing_building_payments=('payment_missing','sum'),
        nonfinite_building_payments=('payment_nonfinite','sum'),
        positive_building_payments=('payment_positive','sum'),
        zero_building_payments=('payment_zero','sum'),negative_building_payments=('payment_negative','sum'))
    annual_u['missing_fraction_of_published_records'] = annual_u.missing_building_payments / annual_u.published_claim_records
    save_table(annual_u,'annual_training_universe.csv',index=True)
    annual_s = train.groupby('loss_year').agg(n=('id','size'),
        mean_nominal=('amountPaidOnBuildingClaim','mean'),median_nominal=('amountPaidOnBuildingClaim','median'),
        mean_2025=('target_2025','mean'),median_2025=('target_2025','median'),
        q25_2025=('target_2025',lambda x:x.quantile(.25)),q75_2025=('target_2025',lambda x:x.quantile(.75)))
    save_table(annual_s,'annual_training_severity.csv',index=True)
    numeric = [c for c in ['building_age','coverage_2025'] if c in train]
    categorical = [c for c in CATEGORIES if c in train]
    fields = numeric + categorical
    missing_flags = pd.DataFrame(index=train.index)
    unknown_flags = pd.DataFrame(index=train.index)
    for col in fields:
        if col in numeric:
            missing_flags[col] = _num(train[col]).isna()
            unknown_flags[col] = False
        else:
            states = train[col].map(lambda value: canonical(value, col))
            missing_flags[col] = states.eq('__MISSING__')
            unknown_flags[col] = states.eq('__UNKNOWN_DOCUMENTATION__')
    missing = pd.DataFrame({'field': fields,
        'missing_count': [int(missing_flags[c].sum()) for c in fields],
        'unknown_documentation_count': [int(unknown_flags[c].sum()) for c in fields]})
    missing['denominator_training_claims'] = len(train)
    missing['missing_fraction'] = missing.missing_count / len(train)
    missing['unknown_documentation_fraction'] = missing.unknown_documentation_count / len(train)
    missing['unavailable_count'] = missing.missing_count + missing.unknown_documentation_count
    missing['unavailable_fraction'] = missing.unavailable_count / len(train)
    missing['known_valid_count'] = len(train) - missing.unavailable_count
    save_table(missing,'missingness_training.csv')
    missing_year = missing_flags.assign(loss_year=train.loss_year).groupby('loss_year')[fields].mean()
    unknown_year = unknown_flags.assign(loss_year=train.loss_year).groupby('loss_year')[fields].mean()
    unavailable_year = missing_year + unknown_year
    save_table(missing_year,'missingness_by_year.csv',index=True)
    save_table(unknown_year,'unknown_codes_by_year.csv',index=True)
    state_year=[]
    for year, group in train.groupby('loss_year'):
        for col in fields:
            state_year.append({'loss_year':year,'field':col,'denominator_training_claims_in_year':len(group),
                'missing_count':int(missing_flags.loc[group.index,col].sum()),
                'unknown_documentation_count':int(unknown_flags.loc[group.index,col].sum()),
                'missing_fraction':missing_year.loc[year,col],
                'unknown_documentation_fraction':unknown_year.loc[year,col]})
    save_table(pd.DataFrame(state_year),'category_state_by_year.csv')
    numeric_summary = pd.DataFrame([{**{'field':c,'missing':int(_num(train[c]).isna().sum())},
        **_num(train[c]).describe(percentiles=[.25,.5,.75,.95,.99]).to_dict()} for c in numeric])
    save_table(numeric_summary,'predictor_numeric_summary.csv')
    coverage_evidence=coverage_transform_evidence(train['coverage_2025'])
    save_table(pd.DataFrame([coverage_evidence]),'coverage_transform_evidence.csv')
    cat_tables = {}
    freq_rows = []
    for col in categorical:
        cat_tables[col] = _summary_by(train,col)
        save_table(cat_tables[col],f'groups_{col}.csv')
        for value,count in _category(train[col]).value_counts(dropna=False).items():
            freq_rows.append({'field':col,'category':str(value),'n':int(count),
                              'fraction_training':count/len(train),
                              'category_label': _decode_label(value, col),
                              'state':'missing' if value=='__MISSING__' else 'documentation-unknown' if canonical(value,col)=='__UNKNOWN_DOCUMENTATION__' else 'documented category; see feature register'})
    save_table(pd.DataFrame(freq_rows),'categorical_frequencies.csv')

    # 01: cohort and data availability.
    fig, ax = plt.subplots(1,3,figsize=(17,5))
    annual_u[['positive_building_payments','zero_building_payments','missing_building_payments','negative_building_payments']].plot.bar(stacked=True,ax=ax[0],width=.85,color=COLORS[:4])
    ax[0].set(xlabel='Loss year',ylabel='Published claim records',title='Source payment states (training years)')
    ax[0].legend(['Positive','Observed zero','Missing','Negative'],fontsize=8)
    ms = missing.sort_values('unavailable_fraction')
    ax[1].barh([LABELS.get(c,c) for c in ms.field],ms.unavailable_fraction*100,color=COLORS[0])
    ax[1].set(xlabel='Missing or undefined code (% of training claims)',title='Predictor availability before imputation')
    administrative=availability.set_index('payment_state').loc[['missing','observed_finite']]
    ax[2].bar([0,1],administrative.nonpayment_reason_present_fraction*100,color=[COLORS[3],COLORS[0]])
    ax[2].set(xticks=[0,1],xticklabels=[f'Missing gross\nn={admin_summary["missing_n"]:,}',f'Observed finite gross\nn={admin_summary["observed_finite_n"]:,}'],
              ylabel='Nonpayment reason reported (%)',ylim=(0,110),title='Administrative pattern in target availability')
    for position,row in enumerate(administrative.itertuples()):
        ax[2].text(position,100*row.nonpayment_reason_present_fraction+2,f'{row.nonpayment_reason_present_n:,}\n{row.nonpayment_reason_present_fraction:.2%}',ha='center',fontsize=8)

    save_figure(fig,'01_data_quality.png','Cohort availability and predictor missingness',
        f'The training-period source contains {len(universe):,} records, including {int(state.payment_zero.sum()):,} observed zero payments and {int(state.payment_missing.sum()):,} missing payments; {len(train):,} claims enter the positive-payment training cohort. Missing and documentation-unknown predictor states are counted separately in the tables. Among missing gross payments, {admin_summary["missing_reason_present_n"]:,} ({admin_summary["missing_reason_present_fraction"]:.2%}) have a reported nonpayment reason, versus {admin_summary["observed_reason_present_fraction"]:.2%} among observed finite gross payments.',
        'Missing targets and known zeros define different excluded populations; predictor missingness must be modeled explicitly.',
        f'Nonpayment reasons describe claims administration and are excluded from X. They also occur in {admin_summary["positive_retained_with_reason_n"]:,} retained positive-payment records, so they are not a perfect replacement for the numeric target; missing is never recoded as zero.',
        'Keep target exclusions separate and fit predictor imputation on training observations only.')

    # 02: marginal target shape; all quantiles from full training.
    fig, ax = plt.subplots(1,3,figsize=(14,4))
    ax[0].hist(y/1000,bins=90,color=COLORS[0]); ax[0].xaxis.set_major_locator(MaxNLocator(nbins=4)); ax[0].xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:,.0f}')); ax[0].set(xlabel='Payment (thousands of 2025 dollars)',ylabel='Claim records',title='Full-range linear histogram')
    ax[1].hist(np.log10(y),bins=70,color=COLORS[1]);ax[1].set(xlabel='log10(payment in 2025 dollars)',ylabel='Claim records',title='Logarithmic payment scale')
    sy = np.sort(y.to_numpy());ax[2].plot(sy/1000,np.arange(1,len(sy)+1)/len(sy),color=COLORS[0])
    ax[2].set_xscale('log');ax[2].set(xlabel='Payment (thousands of 2025 dollars; log)',ylabel='Cumulative claim fraction',title='Empirical CDF')
    save_figure(fig,'02_target_distribution.png','Positive building-payment distribution',
        f'Mean ${summary["mean"]:,.0f}, median ${summary["median"]:,.0f}, IQR ${summary["iqr"]:,.0f}, P99 ${summary["p99"]:,.0f}, and maximum ${summary["maximum"]:,.0f} (2025 dollars).',
        'Large payments can dominate squared-error objectives and motivate a careful comparison of regression benchmarks and dense networks.',
        'The marginal distribution does not establish a conditional Gamma or lognormal likelihood; insured payments also reflect coverage.',
        'Preserve legitimate extremes and evaluate mean predictions and tail behavior later without target resampling.')

    # 03: concentration.
    fig,ax = plt.subplots(1,2,figsize=(11,4))
    ascending = np.sort(y.to_numpy()); claim_share=np.r_[0,np.arange(1,len(y)+1)/len(y)]
    dollar_share=np.r_[0,np.cumsum(ascending)/ascending.sum()]
    ax[0].plot(claim_share*100,dollar_share*100,lw=2);ax[0].plot([0,100],[0,100],ls='--',color='grey')
    ax[0].set(xlabel='Cumulative claims, smallest first (%)',ylabel='Cumulative paid dollars (%)',title='Payment concentration curve')
    ax[1].bar(['Largest 1%','Largest 5%','Largest 10%'],tail.share_total_paid_dollars*100,color=COLORS[:3]);ax[1].set(ylabel='Share of total positive paid dollars (%)',title='Upper-tail dollar shares')
    for i,v in enumerate(tail.share_total_paid_dollars):ax[1].text(i,v*100+.5,f'{v:.1%}',ha='center')
    save_figure(fig,'03_tail_concentration.png','Claim counts and dollar concentration are different',
        '; '.join(f'The largest {row.requested_top_fraction:.0%} of claims account for {row.share_total_paid_dollars:.1%} of paid dollars' for row in tail.itertuples())+'.',
        'A small claim-count share can carry a large share of monetary exposure in the selected positive-payment cohort.',
        'These are insured payment shares, without a denominator of insured properties or flood events.',
        'Use tail-aware descriptive diagnostics later; SMOTE and classification class balancing are inapplicable.')

    # 04: annual distributions.
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    ax[0].bar(annual_u.index,annual_u.published_claim_records,color=COLORS[0],label='All published records')
    ax[0].plot(annual_s.index,annual_s.n,color=COLORS[1],marker='o',label='Retained positive cohort')
    ax[0].set(xlabel='Loss year',ylabel='Claim records',title='Annual claim-record counts');ax[0].legend(fontsize=8)
    ax[1].plot(annual_s.index,annual_s.mean_nominal/1000,marker='o',label='Mean nominal')
    ax[1].plot(annual_s.index,annual_s.mean_2025/1000,marker='o',label='Mean 2025 dollars')
    ax[1].plot(annual_s.index,annual_s.median_2025/1000,ls='--',label='Median 2025 dollars')
    ax[1].set(xlabel='Loss year',ylabel='Building payment (thousands of dollars)',title='Positive-payment severity');ax[1].legend(fontsize=8)
    for axis in ax: axis.set_xticks(np.arange(2000,2019,3))
    peak_year=int(annual_u.published_claim_records.idxmax())
    save_figure(fig,'04_annual_patterns.png','Annual volume and monetary severity',
        f'{peak_year} has the largest training-period source count ({int(annual_u.loc[peak_year,"published_claim_records"]):,} records). Annual real mean severity ranges from ${annual_s.mean_2025.min():,.0f} to ${annual_s.mean_2025.max():,.0f}.',
        'Loss-year composition can shift both observation volume and the conditional-severity modeling population.',
        'Storm mix, coverage, selection, reporting and price changes can all affect annual comparisons; these counts are not exposure-adjusted frequency.',
        'Retain chronological evaluation and investigate distribution shifts later without using held-out outcome plots.')

    # 05: verified county labels when available; no inferred code definitions.
    county_names = _county_names(root)
    county = _summary_by(train,'countyCode',county_names) if 'countyCode' in train else pd.DataFrame()
    if len(county):
        county['county_name'] = county['countyCode'].map(county_names).fillna(county.countyCode)
        save_table(county,'county_training_summary.csv')
        selected=list(county.head(10).countyCode)
        for code in ['12115','12081','12015']:
            if code in set(county.countyCode) and code not in selected:selected.append(code)
        plotc=county.set_index('countyCode').loc[selected].sort_values('n')
        plotc=plotc.loc[plotc.n.ge(MIN_GROUP)]
        county['eligible_detailed_comparison_n30']=county.n.ge(MIN_GROUP)
        fig,ax=plt.subplots(1,2,figsize=(12,5.5))
        ax[0].barh(plotc.county_name,plotc.n,color=COLORS[0]);ax[0].set(xlabel='Retained positive claim records',title='Most represented counties + local counties')
        ax[1].errorbar(plotc['median']/1000,np.arange(len(plotc)),xerr=np.vstack([(plotc['median']-plotc.q25)/1000,(plotc.q75-plotc['median'])/1000]),fmt='o',capsize=3,color=COLORS[1])
        ax[1].set(yticks=np.arange(len(plotc)),yticklabels=plotc.county_name,xlabel='Median and IQR (thousands of 2025 dollars)',title='Severity differs from claim volume')
        topc=county.iloc[0]
        local=county[county.countyCode.isin(['12115','12081','12015'])]
        local_text='; '.join(f'{r.county_name}: n={r.n:,}, median ${r.median:,.0f}' for r in local.itertuples())
        save_figure(fig,'05_counties.png','Geographic concentration and local context',
            f'The most represented county is {topc.county_name} ({int(topc.n):,} claims). '+local_text+'.',
            'Geographic concentration can affect estimation precision and later model stability for local segments.',
            'County payment differences do not identify flood probabilities or exposure-adjusted risk; public location data do not identify properties.',
            'Use county as a categorical predictor with an unseen-category rule; examine group sample sizes in later evaluation.')

    # 06: all retained inputs, with missing/undefined levels visible separately.
    retained_categorical = [c for c in ['occupancy_group','ratedFloodZone','countyCode',
        'numberOfFloorsInTheInsuredBuilding','elevatedBuildingIndicator',
        'basementEnclosureCrawlspaceType','postFIRMConstructionIndicator'] if c in train]
    fig,axs=plt.subplots(3,3,figsize=(16,13))
    axes=axs.ravel()
    age=_num(train.building_age)
    axes[0].hist(age.dropna(),bins=45,color=COLORS[0])
    axes[0].set(xlabel='Years at loss',ylabel='Training claims',title=f'Building age | missing n={age.isna().sum():,}')
    cov=_num(train.coverage_2025)
    axes[1].hist(np.log1p(cov[cov.ge(0)]),bins=55,color=COLORS[1])
    axes[1].set(xlabel='log1p(coverage in 2025 dollars)',ylabel='Training claims',title=f'Coverage | missing n={cov.isna().sum():,}')
    for axis,col in zip(axes[2:],retained_categorical):
        top=categorical_display_counts(train[col],col)
        labels=[]
        for value in top.index:
            if value=='Other documented codes (display only)':label=value
            elif col=='countyCode':label=_decode_label(value,col,county_names)
            else:
                decoded=_decode_label(value,col)
                label=str(value).removesuffix('.0')+': '+decoded if decoded!=str(value) and value!='__MISSING__' else decoded
            labels.append(textwrap.shorten(label,width=39,placeholder='…'))
        colors=[COLORS[1] if v=='__MISSING__' or (v!='Other documented codes (display only)' and canonical(v,col)=='__UNKNOWN_DOCUMENTATION__') else COLORS[0] for v in top.index]
        axis.barh(labels[::-1],top.values[::-1],color=colors[::-1])
        axis.set(xlabel='Training claims',title=LABELS.get(col,col))
        axis.tick_params(axis='y',labelsize=8)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:,.0f}'))
    for axis in axes[2+len(retained_categorical):]:axis.axis('off')
    save_figure(fig,'06_predictors.png','All retained predictor distributions before preprocessing',
        f'The {len(train):,} training claims have {len(numeric)} continuous and {len(retained_categorical)} retained categorical inputs. Building age is {age.isna().mean():.2%} missing; basement/enclosure is {missing.loc[missing.field.eq("basementEnclosureCrawlspaceType"),"missing_fraction"].iloc[0]:.2%} missing. Full-training coverage skewness is {coverage_evidence["raw_skewness"]:.2f} before and {coverage_evidence["log1p_skewness"]:.2f} after log1p.',
        'Every retained categorical input is shown, including basement and post-FIRM; explicit unavailable states prevent common-category displays from concealing data-quality problems.',
        'Rare substantive codes are grouped only for display; complete counts and official labels remain in categorical_frequencies.csv. Code semantics are categorical, not ordered numeric measurements.',
        'Fit imputation, scaling and category pooling on training only; the log1p coverage choice compresses scale without target-driven feature selection.')

    # 07: full-data group quantiles; scatter only is sampled.
    fig,axs=plt.subplots(2,2,figsize=(13,9))
    scatter=train.sample(n=min(12000,len(train)),random_state=SEED)
    if 'coverage_2025' in train:
        mask=scatter.coverage_2025.gt(0)
        axs[0,0].scatter(scatter.loc[mask,'coverage_2025']/1000,scatter.loc[mask,'target_2025']/1000,s=3,alpha=.15,rasterized=True)
        axs[0,0].set(xscale='log',yscale='log',xlabel='Coverage (thousands of 2025 dollars)',ylabel='Payment (thousands of 2025 dollars)',title=f'Coverage–payment | plot sample n={int(mask.sum()):,}')
    age_data=age_relationship_summary(train)
    save_table(age_data,'relationship_age_bins.csv')
    def group_interval(axis,frame,labelcol,title,show_all_counts=False):
        z=frame.copy() if show_all_counts else frame.loc[frame.n.ge(MIN_GROUP)].head(12).copy()
        if z.empty:axis.text(.5,.5,'No groups meet n ≥ 30',ha='center');return
        detailed=z.n.ge(MIN_GROUP)
        positions=np.arange(len(z))
        if detailed.any():
            values=z.loc[detailed]
            axis.errorbar(values['median']/1000,positions[detailed],xerr=np.vstack([(values['median']-values.q25)/1000,(values.q75-values['median'])/1000]),fmt='o',capsize=3,color=COLORS[0])
        if show_all_counts:
            assert int(z.n.sum())==len(train), 'Every age row must remain visible in the plot'
            for position,row in zip(positions,z.itertuples()):
                if row.n<MIN_GROUP:axis.text(.02,position,'Count only (small group)',transform=axis.get_yaxis_transform(),fontsize=7,color='#737373',va='center')
        axis.set(yticks=positions,yticklabels=[f'{v} (n={n:,})' for v,n in zip(z[labelcol],z.n)],xlabel='Median and IQR (thousands of 2025 dollars)',title=title)
        axis.tick_params(axis='y',labelsize=8)
        z['display_type']=np.where(detailed,'median and empirical IQR','count only; sparse group')
        return z
    age_display=group_interval(axs[0,1],age_data,'age_band','Building age bands | every record counted',show_all_counts=True)
    save_table(age_display[['age_band','lower_age','upper_age','n','is_displayed','display_type']],'age_plot_display.csv')
    for axis,col in zip(axs[1,:],['occupancy_group','ratedFloodZone']):
        if col in cat_tables:group_interval(axis,cat_tables[col],col,LABELS[col]+' | groups n ≥ 30')
    occ=cat_tables.get('occupancy_group',pd.DataFrame())
    eligible=occ[occ.n.ge(MIN_GROUP)] if len(occ) else occ
    occ_range=f'Common residential/nonresidential occupancy-group medians among groups with n ≥ 30 span ${eligible["median"].min():,.0f}–${eligible["median"].max():,.0f}.' if len(eligible) else 'Occupancy groups have insufficient support for detailed comparisons.'
    oldest=age_data.loc[age_data.age_band.eq('120–200')].iloc[0]
    age_reconciliation={'plotted_age_category_records':int(age_display.n.sum()),'denominator_training_records':len(train),
        'oldest_age_category':'120–200','oldest_age_category_n':int(oldest.n),'missing_age_n':int(train.building_age.isna().sum()),
        'maximum_observed_age':float(train.building_age.max()),'small_group_policy':'Every age category/count shown; severity median/IQR drawn only when n >=30'}
    save_figure(fig,'07_feature_relationships.png','Exploratory relationships with positive-payment severity',
        occ_range+f' The scatter uses a seed-{SEED} sample of at most 12,000 claims; group statistics use all {len(train):,} training claims. Age categories reconcile to {int(age_data.n.sum()):,}, including {int(oldest.n):,} records aged 120–200 and {int(train.building_age.isna().sum()):,} missing ages.',
        'Group differences and nonlinear numeric relationships motivate explicit predictor choices and a later nonlinear-model comparison; the common occupancy grouping has meaning across coding eras.',
        'These are noncausal marginal relationships with empirical IQRs, not uncertainty intervals or feature importance. Sparse age groups are displayed as counts without a detailed severity interval.',
        'Retain all age-group counts and compare later model residuals by segment without choosing predictors from held-out outcomes.')

    # 08: associations plus temporal availability.
    assoc_cols=[c for c in ['building_age','coverage_2025','target_2025'] if c in train]
    corr_frame=train[assoc_cols].apply(_num)
    pearson=corr_frame.corr('pearson');spearman=corr_frame.corr('spearman')
    save_table(pearson,'numeric_pearson.csv',index=True);save_table(spearman,'numeric_spearman.csv',index=True)
    pair_counts=corr_frame.notna().astype(int).T.dot(corr_frame.notna().astype(int));save_table(pair_counts,'numeric_association_pair_counts.csv',index=True)
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),gridspec_kw={'width_ratios':[1,1,1.8]})
    for axis,matrix,title in zip(axs[:2],[pearson,spearman],['Pearson correlation','Spearman rank correlation']):
        im=axis.imshow(matrix,vmin=-1,vmax=1,cmap='BrBG')
        short=['Age' if c=='building_age' else 'Coverage' if c=='coverage_2025' else 'Payment' for c in assoc_cols]
        axis.set(xticks=range(len(short)),xticklabels=short,yticks=range(len(short)),yticklabels=short,title=title)
        for i in range(len(matrix)):
            for j in range(len(matrix)):axis.text(j,i,f'{matrix.iloc[i,j]:.2f}',ha='center',va='center',fontsize=10)
        axis.grid(False)
    im2=axs[2].imshow(unavailable_year.T*100,aspect='auto',vmin=0,vmax=100,cmap='YlOrBr')
    axs[2].set(xticks=range(0,len(missing_year),2),xticklabels=missing_year.index[::2],yticks=range(len(missing_year.columns)),yticklabels=[LABELS.get(c,c) for c in missing_year],xlabel='Loss year',title='Missing or undefined codes (% by year)')
    axs[2].tick_params(axis='y',labelsize=7);axs[2].grid(False);fig.colorbar(im2,ax=axs[2],fraction=.03,pad=.02)
    pear_cov=pearson.loc['coverage_2025','target_2025'] if 'coverage_2025' in pearson else np.nan
    spear_cov=spearman.loc['coverage_2025','target_2025'] if 'coverage_2025' in spearman else np.nan
    save_figure(fig,'08_associations_missingness.png','Continuous associations and changing field availability',
        f'Coverage–payment Pearson r = {pear_cov:.3f} and Spearman rho = {spear_cov:.3f}; matrices use pairwise observed values and saved pair counts.',
        'Different linear and rank associations can reveal tail sensitivity or nonlinearity; temporal missingness or undefined codes can change the input distribution.',
        'Identifiers and numeric category codes are excluded. Correlations do not measure fitted-model importance or establish causation.',
        'Preserve missingness indicators, train-only statistics and chronological evaluation; assess nonlinear effects only in later model development.')

    # 09: constraints are flags, never universal ceilings.
    coverage=_num(train.coverage_2025)
    valid_cov=coverage.gt(0)
    ratio=y.div(coverage).where(valid_cov)
    nominal_cov = _num(train['totalBuildingInsuranceCoverage']) if 'totalBuildingInsuranceCoverage' in train else coverage
    nominal_pay = _num(train.amountPaidOnBuildingClaim)
    at_nominal = valid_cov & np.isclose(nominal_pay,nominal_cov,rtol=0,atol=.50)
    near_cap=valid_cov & ratio.between(.99,1.01)
    above=valid_cov & ratio.gt(1.01)
    flags=pd.DataFrame({'n_training':len(train),'coverage_positive_n':int(valid_cov.sum()),
        'coverage_missing_n':int(coverage.isna().sum()),'coverage_nonpositive_n':int(coverage.le(0).sum()),
        'payment_equals_coverage_within_50c_n':int(at_nominal.sum()),'payment_within_1pct_coverage_n':int(near_cap.sum()),
        'payment_above_coverage_1pct_n':int(above.sum()),'denominator':'training claims with finite positive coverage'},index=[0])
    for c in ['payment_equals_coverage_within_50c_n','payment_within_1pct_coverage_n','payment_above_coverage_1pct_n']:
        flags[c.replace('_n','_fraction')]=flags[c]/valid_cov.sum()
    save_table(flags,'coverage_constraints.csv')
    byocc=train.assign(_occupancy=_category(train.occupancyType),coverage_usable=valid_cov,near_coverage=near_cap,above_coverage=above,exact_coverage=at_nominal).groupby('_occupancy').agg(n=('id','size'),usable_coverage_n=('coverage_usable','sum'),near_coverage_n=('near_coverage','sum'),above_coverage_n=('above_coverage','sum'),exact_coverage_n=('exact_coverage','sum'))
    byocc['above_coverage_fraction_usable']=byocc.above_coverage_n/byocc.usable_coverage_n.replace(0,np.nan)
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    vals=ratio.dropna();ax[0].hist(vals.clip(upper=2),bins=np.linspace(0,2,81),color=COLORS[0]);ax[0].axvline(1,color=COLORS[1],ls='--');ax[0].set(yscale='log',xlabel='Payment / building coverage (values > 2 shown at 2)',ylabel='Claim records (log axis)',title='Observed payment-to-coverage ratio')
    byocc['eligible_detailed_comparison_n30']=byocc.usable_coverage_n.ge(MIN_GROUP)
    save_table(byocc,'coverage_constraints_by_occupancy.csv',index=True)
    pocc=byocc.loc[byocc.eligible_detailed_comparison_n30].sort_values('n',ascending=False).head(10)
    ax[1].barh([f'{code} (n={count:,})' for code,count in zip(pocc.index,pocc.usable_coverage_n)][::-1],(pocc.above_coverage_fraction_usable*100).values[::-1],color=COLORS[1]);ax[1].set(xlabel='Above coverage by >1% (% of usable coverage)',ylabel='Raw occupancy code (audit)',title='Apparent inconsistencies | groups n ≥ 30')
    save_figure(fig,'09_coverage_constraints.png','Coverage relationships and review flags',
        f'Among {int(valid_cov.sum()):,} claims with positive observed coverage, {int(at_nominal.sum()):,} ({at_nominal.sum()/max(1,valid_cov.sum()):.1%}) equal nominal coverage within $0.50 and {int(above.sum()):,} ({above.sum()/max(1,valid_cov.sum()):.3%}) exceed coverage by more than 1%.',
        'Coverage can constrain observed payment and create bunching, affecting a severity model’s interpretation.',
        'Occupancy and policy definitions matter. Published payment and coverage fields may not be directly comparable for every policy; the plot caps ratios only for display.',
        'Retain these observations as audit flags and avoid a universal occupancy-independent payment ceiling.')

    # Monthly contextual series, entirely within training dates.
    monthly=make_monthly_panel(universe,train,source_complete)
    save_table(monthly,'monthly_panel.csv',index=True)
    save_table(monthly_series_dictionary(),'monthly_series_dictionary.csv')
    seasonal=month_of_year_summary(monthly,universe)
    save_table(seasonal,'month_of_year_summary.csv',index=True)
    monthpeak=monthly.published_claim_records.idxmax()
    peakn=int(monthly.loc[monthpeak,'published_claim_records'])
    top3share=monthly.published_claim_records.nlargest(3).sum()/monthly.published_claim_records.sum()
    fig,ax=plt.subplots(3,1,figsize=(13,9),sharex=True)
    ax[0].plot(monthly.index,monthly.published_claim_records,color=COLORS[0]);ax[0].set(ylabel='Published claim records',title='Count: all published records in each loss month')
    ax[1].plot(monthly.index,monthly.sum_observed_positive_2025/1e6,color=COLORS[0],label='2025 dollars');ax[1].plot(monthly.index,monthly.sum_observed_positive_nominal/1e6,color=COLORS[1],alpha=.8,label='Nominal dollars');ax[1].set(ylabel='Observed positive payment (millions)',title='Total: observed positive payments grouped by loss month');ax[1].legend(fontsize=8)
    unavailable=monthly.payment_observed_finite_records.eq(0)
    for date in monthly.index[unavailable]:
        for axis in ax: axis.axvspan(date,date+pd.offsets.MonthBegin(1),color='#a35e73',alpha=.12,lw=0)
    availability_axis=ax[0].twinx()
    availability_axis.plot(monthly.index,monthly.target_missing_fraction*100,color='#a35e73',alpha=.75,lw=.9)
    availability_axis.set_ylabel('Missing building payments (%)',color='#a35e73')
    availability_axis.set_ylim(0,100);availability_axis.grid(False)
    ax[2].plot(monthly.index,monthly.mean_positive_2025/1000,color=COLORS[0],label='Mean');ax[2].plot(monthly.index,monthly.median_positive_2025/1000,color=COLORS[1],alpha=.8,label='Median');ax[2].set(xlabel='Loss month',ylabel='Severity (thousands of 2025 dollars)',title='Average: observed positive payment per contributing claim');ax[2].legend(fontsize=8)
    save_figure(fig,'10_monthly_series.png','Monthly count, observed payment total and severity',
        f'{monthpeak:%B %Y} is the highest-volume training loss month ({peakn:,} published records); the three largest months account for {top3share:.1%} of training-period published records.',
        'A disaster-related volume spike need not imply an equally large shift in average positive severity.',
        f'Record counts are not exposure-adjusted frequency; loss-month sums are neither cash paid that month nor ultimate damage. The purple line is payment missingness; shading marks {int(unavailable.sum())} months without finite observed payments. Unknown totals are not zero; other observed subtotals may be partial.',
        'Use these monthly series as descriptive context only; the supervised unit remains one claim record.')

    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    month_arrays=[np.log1p(monthly.loc[monthly.index.month==m,'published_claim_records'].dropna()) for m in range(1,13)]
    ax[0].boxplot(month_arrays,tick_labels=[f'{name}\nn={len(values)}' for name,values in zip(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],month_arrays)],showfliers=True,flierprops={'markersize':3});ax[0].set(xlabel='Calendar month (19 years)',ylabel='log1p(published claim-record count)',title='Count distribution across loss years')
    sev_arrays=[monthly.loc[monthly.index.month==m,'mean_positive_2025'].dropna()/1000 for m in range(1,13)]
    ax[1].boxplot(sev_arrays,tick_labels=[f'{name}\nn={len(values)}' for name,values in zip(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],sev_arrays)],showfliers=True,flierprops={'markersize':3});ax[1].set(xlabel='Calendar month (nonempty positive-payment months)',ylabel='Monthly mean severity (thousands of 2025 dollars)',title='Monthly means across loss years (equal month weights)')
    maxmo=int(seasonal.mean_published_count.idxmax());minmo=int(seasonal.mean_published_count.idxmin())
    save_figure(fig,'11_month_of_year.png','Calendar-month patterns and disaster-spike sensitivity',
        f'Month {maxmo} has the largest mean record count ({seasonal.loc[maxmo,"mean_published_count"]:,.1f}), compared with month {minmo} ({seasonal.loc[minmo,"mean_published_count"]:,.1f}); per-month contributing observations are saved in the supporting table.',
        'A monthly period of 12 is the correct calendar frequency for examining a recurring annual pattern.',
        'Each boxplot observation is one loss-year month, so the severity panel weights months equally, not claim records. Supporting tables also provide pooled claim-weighted means/medians. Disaster spikes can drive means; these plots establish neither stable seasonality nor a multi-year cycle.',
        'Treat seasonal descriptions as contextual and assess dependence with robust decomposition and ACF, without adding target-derived seasonal features.')

    fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True)
    ax[0].plot(monthly.index,monthly.published_claim_records,color='#adb7bd',lw=1,label='Observed count')
    ax[0].plot(monthly.index,monthly.count_centered_2_by_12,color=COLORS[0],lw=2,label='Centered 2-by-12 (uses future 6 months)')
    ax[0].plot(monthly.index,monthly.count_trailing_12,color=COLORS[1],lw=1.7,label='Trailing 12 (past/current only)');ax[0].set(ylabel='Published claim-record count',title='Smoothers use different information sets');ax[0].legend(fontsize=8)
    ax[1].plot(monthly.index,monthly.count_centered_2_by_12,label='Centered',lw=2)
    ax[1].plot(monthly.index,monthly.count_trailing_12,label='Trailing',lw=1.7)
    ax[1].set(xlabel='Loss month',ylabel='Smoothed claim-record count',title='Trend display (unsmoothed spikes omitted)');ax[1].legend(fontsize=8)
    smoother_gap=(monthly.count_centered_2_by_12-monthly.count_trailing_12).abs().max()
    save_figure(fig,'12_centered_smoother.png','Correctly aligned centered 2-by-12 moving average',
        f'The centered smoother has {monthly.count_centered_2_by_12.isna().sum():,} undefined endpoints/gaps; its maximum absolute difference from the trailing 12-month mean is {smoother_gap:,.1f} records.',
        'Even-period smoothing requires endpoint half-weights to align the trend estimate to an actual month.',
        'The centered value at month t uses t−6 through t+6 and is available only ex post; the trailing mean reacts with a different delay.',
        'Keep both smoothers outside X and retain undefined endpoints rather than extrapolating them.')

    decomposition_status='not run: complete source universe not verified'
    temporal={'peak_loss_month':str(monthpeak.date()),'peak_loss_month_count':peakn,
              'top_three_month_count_share':float(top3share),'max_mean_calendar_month':maxmo,
              'max_mean_calendar_month_count':float(seasonal.loc[maxmo,'mean_published_count']),
              'centered_smoother_undefined':int(monthly.count_centered_2_by_12.isna().sum()),
              'max_centered_trailing_difference':float(smoother_gap)}
    if source_complete and monthly.published_claim_records.notna().all() and len(monthly)>=24:
        z=monthly.log1p_count
        classical=seasonal_decompose(z,model='additive',period=12,extrapolate_trend=0)
        stl_specification=STL(z,period=12,seasonal=13,robust=True)
        robust=stl_specification.fit()
        ct=pd.DataFrame({'observed_log1p_count':z,'trend':classical.trend,'seasonal':classical.seasonal,'remainder':classical.resid},index=monthly.index)
        st=pd.DataFrame({'observed_log1p_count':z,'trend':robust.trend,'seasonal':robust.seasonal,'remainder':robust.resid,'robust_weight':robust.weights},index=monthly.index)
        save_table(ct,'classical_components.csv',index=True);save_table(st,'stl_components.csv',index=True)
        assert np.allclose(ct.dropna().observed_log1p_count,ct.dropna()[['trend','seasonal','remainder']].sum(axis=1))
        assert np.allclose(st.observed_log1p_count,st[['trend','seasonal','remainder']].sum(axis=1))
        assert ct.trend.iloc[:6].isna().all() and ct.trend.iloc[-6:].isna().all()
        decomposition_parameters={'training_start':'2000-01-01','training_end':'2018-12-01','input':'log1p(published_claim_records)','count_denominator':'all published training-period source records; before target eligibility','classical':{'model':'additive','period':12,'two_sided':True,'extrapolate_trend':0,'trend_filter':'centered 2-by-12, endpoint weights 1/24 and interior weights 1/12'},'stl':stl_specification.config,'purpose':'ex-post training-only EDA; no component is in X'}
        (tables/'decomposition_parameters.json').write_text(json.dumps(decomposition_parameters,indent=2))
        fig,ax=plt.subplots(3,2,figsize=(13,9),sharex=True,sharey='row')
        for j,(frame,title) in enumerate([(ct,'Classical additive (period 12)'),(st,'Robust STL (period 12; seasonal 13)')]):
            for i,col in enumerate(['trend','seasonal','remainder']):
                ax[i,j].plot(frame.index,frame[col],lw=1,color=COLORS[j]);ax[i,j].set(ylabel=f'{col.capitalize()} (log1p count units)')
                if i==0:ax[i,j].set_title(title)
                if i==2:ax[i,j].set_xlabel('Training loss month')
        classical_peak=float(ct.loc[monthpeak,'remainder']);robust_peak=float(st.loc[monthpeak,'remainder'])
        temporal.update({'peak_month_classical_remainder':classical_peak,'peak_month_robust_stl_remainder':robust_peak,
                         'classical_seasonal_peak_to_trough':float(ct.seasonal.max()-ct.seasonal.min()),
                         'robust_stl_seasonal_peak_to_trough':float(st.seasonal.max()-st.seasonal.min()),
                         'stl_robust_downweighted_months_below_half':int((st.robust_weight<.5).sum())})
        save_figure(fig,'13_decomposition.png','Classical and robust decomposition of log1p monthly counts',
            f'At the highest-volume month ({monthpeak:%Y-%m}), the classical remainder is {classical_peak:.3f} and the robust STL remainder is {robust_peak:.3f} log1p-count units. Robust STL downweights {(st.robust_weight<.5).sum():,} months below weight 0.5.',
            'The decomposition comparison shows how disaster spikes can affect estimated trend and seasonal components.',
            'Classical decomposition assumes a fixed seasonal pattern and loses trend endpoints; robust STL settings differ from R defaults. log1p(count) is a practical zero-safe transform, not an exact multiplicative log identity.',
            'Keep the complete-series decomposition outside claim-level model inputs and assess temporal changes without declaring stationarity.')
        decomposition_status='completed: full training monthly count index, period 12, log1p count; STL seasonal=13 robust=True'
        lag_max=min(48,len(z)//4)
        acfl=acf(z,nlags=lag_max,fft=True);acfd=acf(z.diff().dropna(),nlags=lag_max,fft=True)
        acft=pd.DataFrame({'lag_months':np.arange(lag_max+1),'acf_log1p_count':acfl,'acf_first_difference_log1p_count':acfd})
        save_table(acft,'monthly_acf.csv')
        fig,ax=plt.subplots(1,2,figsize=(12,4.5))
        for axis,values,title in zip(ax,[acfl,acfd],['Levels: log1p monthly record count','First difference of log1p monthly count']):
            markerline,stemlines,baseline=axis.stem(np.arange(1,lag_max+1),values[1:],basefmt=' ')
            plt.setp(stemlines,color=COLORS[0],linewidth=1);plt.setp(markerline,color=COLORS[0],markersize=3)
            axis.axhline(0,color='grey',lw=.8);axis.set(xlabel='Lag (months)',ylabel='Autocorrelation',title=title,ylim=(-1,1))
            for lag in [12,24,36,48]:
                if lag<=lag_max:axis.axvline(lag,color='grey',alpha=.2,ls='--')
        temporal.update({'acf_level_lag1':float(acfl[1]),'acf_level_lag12':float(acfl[12]),
                         'acf_difference_lag1':float(acfd[1]),'acf_difference_lag12':float(acfd[12])})
        save_figure(fig,'14_acf.png','Descriptive serial dependence before and after differencing',
            f'At lag 1, ACF changes from {acfl[1]:.3f} in log1p count levels to {acfd[1]:.3f} after first differencing; lag-12 values are {acfl[12]:.3f} and {acfd[12]:.3f}, respectively.',
            'Shared temporal structure can make aggregate relationships misleading and violates a simple picture of independent monthly observations.',
            'ACF is descriptive evidence rather than proof of stationarity, independence or a preferred forecasting specification. No inferential confidence bands assume independent claims.',
            'Do not infer that CPI rebasing removes dependence or that individual claim targets require differencing; reserve forecasting for a separately defined task.')

    # Scientific integrity and temporal alignment checks; small fixtures only
    # verify algorithms and never become empirical project observations.
    fixture=pd.Series(np.arange(37,dtype=float))
    centered=centered_2_by_12(fixture)
    assert centered.iloc[:6].isna().all() and centered.iloc[-6:].isna().all()
    assert np.allclose(centered.iloc[6:-6],fixture.iloc[6:-6])
    assert len(monthly)==228 and monthly.index.equals(pd.date_range('2000-01-01','2018-12-01',freq='MS',name='loss_month'))
    assert monthly.payment_positive_records.sum()==state.payment_positive.sum()
    assert monthly.published_claim_records.sum()==len(universe)
    if source_complete:
        assert monthly.count_centered_2_by_12.isna().sum()==12
    assert math.isclose(float(y.sum()),float(tail.denominator_paid_dollars_2025.iloc[0]),rel_tol=1e-12)
    metadata={'cohort':'retained positive-payment training claims; 2000–2018 loss dates only',
        'monthly_universe':'all published Florida records with training-period loss dates, before positive-payment filtering',
        'source_complete':bool(source_complete),'training_n':len(train),'training_universe_n':len(universe),
        'target_summary':summary,'tail_concentration':tails,'temporal':temporal,
        'payment_availability_audit':admin_summary,'age_plot_reconciliation':age_reconciliation,
        'coverage_flags':flags.to_dict(orient='records')[0],'coverage_transform_evidence':coverage_evidence,'maximum_payment_review':maximum_review,
        'county_labels_verified':bool(county_names),'county_labels_reference':'official county file in data/raw or provenance; raw county codes shown if unavailable',
        'county_local_summary':county[county.countyCode.isin(['12115','12081','12015'])].to_dict('records') if len(county) else [],
        'decomposition_status':decomposition_status,'decomposition_parameters':decomposition_parameters if decomposition_status.startswith('completed') else None,'plot_scatter_seed':SEED,'plot_scatter_max_n':12000,
        'minimum_group_size':MIN_GROUP,'figures':figure_paths,'tables':table_paths,'captions':captions,
        'monthly_sum_rule':'Observed-positive subtotal; known zero when at least one finite payment exists but no positives, or a complete universe month is empty. All-unknown payment month remains NaN. Partial observed totals are flagged. Severity is undefined without observed positives.',
        'multiplicative_identity':'For strictly positive z=T*S*R: log(z)=log(T)+log(S)+log(R). log1p(count) is not this identity for the original count series.',
        'checks':{'training_only':True,'monthly_index_228_months':True,'centered_alignment_linear_fixture':True,
                  'monthly_count_reconciliation':True,'positive_count_reconciliation':True,'target_sum_reconciliation':True}}
    def default(value):
        if isinstance(value,(np.integer,np.floating)):return value.item()
        if isinstance(value,(pd.Timestamp,Path)):return str(value)
        if isinstance(value,np.bool_):return bool(value)
        raise TypeError(type(value).__name__)
    (tables/'eda_summary.json').write_text(json.dumps(metadata,indent=2,default=default,allow_nan=True))
    pd.DataFrame(captions).to_csv(tables/'figure_captions.csv',index=False)
    return metadata
