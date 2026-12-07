"""Finished academic narrative populated from saved full-training statistics."""
import base64,json,re,html
from pathlib import Path
import pandas as pd
import markdown


def write_reports(root,cs,pm,es,checks):
    root=Path(root); out=root/'reports';out.mkdir(exist_ok=True)
    manifest=json.loads((root/'provenance/manifest.json').read_text())
    monthly=pd.read_csv(root/'tables/monthly_panel.csv')
    zero_count_months=int(monthly.published_claim_records.eq(0).sum())
    unknown_payment_months=int(monthly.payment_observed_finite_records.eq(0).sum())
    partial_months=int(monthly.observed_total_is_partial.sum())
    coverage_evidence=es['coverage_transform_evidence']
    admin=es['payment_availability_audit']
    age_reconciliation=es['age_plot_reconciliation']
    occupancy_audit=pd.read_csv(root/'tables/occupancy_codes_by_split.csv',dtype={'raw_occupancy_code':'string'})
    raw_codes=pd.to_numeric(occupancy_audit.raw_occupancy_code,errors='coerce')
    rr2_test_n=int(occupancy_audit.loc[occupancy_audit.split.eq('test') & raw_codes.between(11,19),'records'].sum())
    test_n=int(cs['splits']['test'])
    train_rr2_n=int(occupancy_audit.loc[occupancy_audit.split.eq('train') & raw_codes.between(11,19),'records'].sum())
    validation_rr2_n=int(occupancy_audit.loc[occupancy_audit.split.eq('validation') & raw_codes.between(11,19),'records'].sum())
    training_qc=pd.read_csv(root/'tables/training_quality_summary.csv').set_index('check')
    jan1_count=int(training_qc.loc['construction_january1','count'])
    jan1_denom=int(training_qc.loc['construction_january1','denominator'])
    rank_audit=pd.read_csv(root/'tables/classical_design_audit.csv').iloc[0]
    maximum_review=es['maximum_payment_review']
    event_coverage=pd.read_csv(root/'tables/event_field_coverage.csv')
    fico_training=event_coverage.loc[event_coverage.field.eq('ficoNumber') & event_coverage.split.eq('train') & event_coverage.population.eq('positive-payment before event embargo')].iloc[0]
    unusual_date_count=int(training_qc.loc['construction_1492_10_12_uncertain','count'])
    first_page_note=''
    if (root/'provenance/first_page_revalidation.json').exists():
        first_page_audit=json.loads((root/'provenance/first_page_revalidation.json').read_text())
        first_page_note=f"An acquisition timing limitation is retained explicitly: the initial exploratory first-page response preceded the formal metadata-start observation. During this audit, {int(first_page_audit['records']):,} first-page records were independently retrieved again and their canonical record fingerprint exactly matched the original under unchanged before/after source metadata. The separate response and checks are preserved in `provenance/first_page_revalidation.json`; no original raw data or manifest was overwritten. This later consistency check does not retroactively create a pre-probe metadata observation."
    def table(name,cols=None,head=None):
        d=pd.read_csv(root/'tables'/f'{name}.csv',dtype={'reason_code':'string'} if name=='nonpayment_reason_training' else None)
        if cols:d=d[cols]
        if head:d=d.head(head)
        if name=='target_summary': d=d.T.reset_index().rename(columns={'index':'statistic',0:'training value'})
        if name=='tail_concentration':
            d=d[['requested_top_fraction','claim_count','actual_claim_fraction','share_total_paid_dollars','denominator_claims']].copy()
            for k in ['requested_top_fraction','actual_claim_fraction','share_total_paid_dollars']:d[k]=d[k].map(lambda v:f'{100*v:.2f}%')
            d=d.rename(columns={'requested_top_fraction':'Largest-payment group','claim_count':'Records','actual_claim_fraction':'Actual record share','share_total_paid_dollars':'Paid-dollar share','denominator_claims':'Training denominator'})
        for c in d.select_dtypes('number'):
            if 'percent' in str(c).lower():
                d[c]=d[c].map(lambda value:f'{value:.4f}' if pd.notna(value) else 'undefined'); continue
            d[c]=d[c].map(lambda x:f'{x:,.2f}' if pd.notna(x) and x%1 else f'{x:,.0f}' if pd.notna(x) else 'undefined')
        return d.fillna('undefined').to_markdown(index=False)
    money=lambda v:f'${float(v):,.0f}'
    n=lambda v:f'{int(v):,}'
    y=es['target_summary'];t=es['temporal']; tail=es['tail_concentration']
    flow=pd.read_csv(root/'tables/cohort_flow.csv')
    flowtext='; '.join(f"{r.first_exclusion_reason.replace('_',' ')}: {n(r.excluded)} ({r.percent_of_downloaded:.4f}% of downloaded)" for r in flow.itertuples() if r.excluded)
    shapes='\n'.join(f"| {s.title()} | {n(cs['splits'].get(s,0))} | {pm['shapes'][s]['X']} | {pm['shapes'][s]['y']} | {pm['shapes'][s]['X_classical']} |" for s in ['train','validation','test'])
    details=f'''# Predicting Florida Flood Claim Severity Using FEMA NFIP Data
## Section 1: Data and Prediction Problem Setup

**Scope:** completed data acquisition, audit, preprocessing and descriptive EDA for the 20% Section 1 rubric. No benchmark or neural prediction model is fitted. All substantive target EDA uses the fixed 2000–2018 training period; 2019–2020 validation and 2021–2023 test outcomes remain reserved for later model development/evaluation.

The frozen extract contains **{n(cs['downloaded'])} published records** and the final supervised cohort contains **{n(cs['retained'])} positive-payment records**, after {n(cs['excluded'])} exclusions. The neural representation contains **{len(pm['feature_names'])} columns** from {len(pm['numeric_features'])+len(pm['categorical_features'])} retained raw/derived predictors; the classical view contains {len(pm['classical_feature_names'])} columns before its future intercept. Checkpointed acquisition began {manifest['started_utc']} and completed {manifest['completed_utc']}. The source data refresh was {manifest['source_signature']['lastDataSetRefresh']}. These timestamps describe this extraction, rather than a historical point-in-time reconstruction.

## (a) Dataset, domain and prediction problem
### Insurance setting and research motivation

The National Flood Insurance Program (NFIP), administered by FEMA, provides flood insurance whose building and contents coverages are distinct. Insured payments support recovery while creating a practical need to estimate payment severity conditional on information about an insured structure. The present target uses building payments alone: contents and Increased Cost of Compliance payments are excluded. [NFIP coverage overview](https://www.floodsmart.gov/flood-insurance-basics); [FEMA official dataset and dictionary](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3).

Florida provides an important catastrophe-exposed setting, with storm surge and rainfall-driven flooding affecting insured structures. The National Hurricane Center documents Hurricane Ian flooding in Charlotte, Sarasota and Manatee counties, providing specific local motivation without using held-out 2022 payment outcomes to select a model. These three counties are reported separately in the training geographic summaries. Their official Census codes are 12015, 12115 and 12081, respectively. [NHC Hurricane Ian report, p.11](https://www.nhc.noaa.gov/data/tcr/AL092022_Ian.pdf); [Census county-code reference](https://www2.census.gov/geo/docs/reference/codes2020/national_county2020.txt).

The decision context is retrospective conditional payment estimation and, in later model evaluation, identifying groups with poorly estimated large claims. Mixed categorical and continuous inputs, coverage constraints, nonlinear relationships and potential interactions make a comparison between conventional regression and a feedforward dense network scientifically reasonable. They do not establish that deep learning will improve predictions. Network complexity, data limitations and temporal shift may offset any flexibility; superiority is a hypothesis for later reserved evaluation. This follows the empirical framing of Week 2 Deep Neural Networks, slides 10–11.

### Unit, estimand and interpretation

The geographic scope is Florida and loss dates span 2000 through 2023 inclusive. FEMA describes the source as flood-insurance **claims transactions**. Accordingly, the unit is a published claim record/transaction with its FEMA record `id`; a unique published ID does not prove a unique incident, a unique property or an independent loss. Occupancy types are retained across the cohort, including nonresidential and multiunit records, rather than silently restricting to single-family homes. [Dataset description and dictionary](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3).

Let Y₂₀₂₅ denote the observed building payment rebased to 2025 purchasing power and let X contain the conservative building and coverage predictors. The estimand is

**μ(x) = E[Y₂₀₂₅ | X=x, Florida, loss year ∈ 2000–2023, observed finite building payment >0].**

This is positive observed-payment severity. It does not estimate claim frequency, flood probability, expected loss per insured property, total economic damage or a complete premium. Excluding zeros conditions the population on a payment having been observed and paid; a model of all reported claims would require a separate explicit design. Missing payment is not an observed zero, and neither is a count model's latent structural zero. Payments reflect coverage, deductibles and claims administration as well as physical damage. Paid-to-date values observed at extraction need not be ultimate settled losses. Restricting loss years to 2023 and earlier reduces the recency of development, but the data do not establish that every claim is closed or fully developed.

The intended eventual information set comprises conservative structure and coverage descriptors that could be useful at claim notification, before adjustment and final payment. Their documented semantic role as policy/building characteristics is the basis for inclusion, rather than the availability of a historical version timestamp. However, this historical extract does not establish that every retained value existed in the same form at notification. The design is explicitly retrospective and lacks a fully reconstructed point-in-time feature history. In particular, coverage and rated-zone fields can reflect administrative revisions. No causal or operational deployment claim is warranted from this study alone.

Dollar severity is a continuous regression response, even when recorded as whole dollars. Poisson and negative-binomial likelihoods for integer event counts do not become suitable payment distributions because payments are nonnegative. A dollar-payment variance-to-mean ratio changes under rescaling to thousands of dollars and is not a Poisson overdispersion diagnostic. The marginal target histogram averages over a heterogeneous mixture of buildings, coverage limits, occupancies, locations and events; it is different from the distribution of Y conditional on a specified X=x. Thus it cannot establish a conditional Gamma or lognormal distribution for Y|X. Applying IDC 6200 Slides 1, p.8 explicitly, the **random component** specifies the conditional response distribution; the **systematic component** is η(x)=β₀+Σⱼβⱼxⱼ in a GLM; and the **link function** connects the conditional mean to that predictor through g(μ(x))=η(x). A Gaussian identity-link benchmark would use g(μ)=μ; a Gamma/log-link extension would use g(μ)=log(μ), subject to checking its conditional variance/distribution assumptions later. A dense network instead learns a nonlinear function fθ(x) for the prediction target, without making the empirical marginal histogram its conditional likelihood. Pages 2 and 45–46 distinguish response types and mean-prediction quality from distributional modeling. A later OLS/Gaussian benchmark and a dense regression network are planned; Gamma with log link is a defensible actuarial extension, rather than a model demonstrated by these Poisson slides. None is fitted here.

### Original-source acquisition and provenance

The current supported source is [NfipClaims v3](https://www.fema.gov/api/open/v3/NfipClaims). The query filters `state eq 'FL' and yearOfLoss ge 2000 and yearOfLoss le 2023`, retrieves all fields, retaining 84 documented fields in the typed derivative, orders by ascending record ID and pages through at most 10,000 records per request. All {len(manifest['pages'])} pages were saved as lossless compressed JSON responses. The downloaded total reconciles to the filtered API counts before and after acquisition: {n(manifest['count_start'])} and {n(manifest['count_end'])}. Metadata refresh signatures were unchanged across pagination. The reusable downloader uses encoded request parameters, timeouts, bounded retries/backoff, a small bounded request pool and checkpointing; source changes cause an explicit failure instead of silently mixing snapshots.

`provenance/manifest.json` records source version, schema, queries, UTC times, counts and checksums. `provenance/checksums.csv`, `source_register.csv` and the cached dictionary/FAQ/terms provide the audit trail. The normalized Parquet file is an efficient typed derivative; original response bytes remain available in `data/raw/pages/`. A successful count and stable refresh comparison support this acquisition's completeness, but do not prove that every loss in Florida was insured, reported or published by FEMA. The source defines a published record universe, not complete flood exposure.

{first_page_note}

FEMA's FAQ explains that public claims cannot be linked to public policies using a common public identifier. Public locations are anonymized and rounded; they cannot reliably identify individual properties. No claim-policy linkage or property-history reconstruction is attempted. Record-ID disjointness therefore differs from repeated-property separation, which cannot be guaranteed. [Official NFIP data FAQ](https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data).

## (b) Cohort audit and preprocessing
### Audit, eligibility and retained population

The raw audit covers all source fields, types and codes; missing/zero/negative/nonfinite targets; exact duplicate rows; identifier conflicts; repeated predictor profiles; loss/construction dates; county structure and official membership; and payment/coverage flags. Eligibility reasons are mutually exclusive first exclusions, with percentages using the original {n(cs['downloaded'])} records as denominator. The observed exclusions are {flowtext}. Confirmed duplicate copies: {cs['exact_duplicates']}; conflicting-ID records: {cs['conflicting_id_records']}. Matching covariates or rounded geography never cause removal.

{table('cohort_flow')}

*Table 1. Sequential cohort flow. Excluded full records and an ID/reason ledger are preserved separately from supervised examples in `data/processed/`. Zero-valued exclusion rules are retained to show that the audit was performed.*

The detailed QC results, including explicit denominators and percentages, are in `tables/data_quality.csv`; code frequencies, schema audit and construction-date spikes are saved beside it. Parsing failures and loss-year disagreements are quarantined rather than silently reassigned. Negative and nonfinite payments are ineligible for the positive-payment estimand, not replaced with zero. The official payment definition notes that check reissue can create negative amounts; this is an administrative explanation rather than evidence of a negative damage severity. Large positive payments are preserved.

### Administrative pattern in missing building payments

The training source universe, before positive-payment filtering, contains {n(admin['missing_n'])} missing gross building-payment amounts out of {n(admin['source_n'])} records ({admin['missing_fraction']:.2%}). Among these missing amounts, {n(admin['missing_reason_present_n'])} ({admin['missing_reason_present_fraction']:.2%}) carry a nonpayment-reason code, compared with {n(admin['observed_reason_present_n'])} of {n(admin['observed_finite_n'])} finite observed gross-payment records ({admin['observed_reason_present_fraction']:.2%}). These are source-state/administrative comparisons, not a distribution of unobserved payment amounts.

| Training source payment state | Records | Nonpayment reason present | Share within state |
|---|---:|---:|---:|
| Missing gross building payment | {n(admin['missing_n'])} | {n(admin['missing_reason_present_n'])} | {admin['missing_reason_present_fraction']:.2%} |
| Finite observed gross building payment, including zeros | {n(admin['observed_finite_n'])} | {n(admin['observed_reason_present_n'])} | {admin['observed_reason_present_fraction']:.2%} |

*Table 2. Training-source administrative availability. The denominator in the final column is the corresponding payment-state row; `payment_availability_training.csv` additionally separates missing, observed zero, negative, positive and nonfinite values.*

The missing-payment records include {n(admin['missing_net_building_zero_n'])} with recorded net building payment zero, {n(admin['missing_contents_payment_n'])} with missing contents payment, {n(admin['missing_icc_payment_n'])} with missing ICC payment and {n(admin['missing_most_recent_payment_date_n'])} without a most-recent-payment date. Nevertheless, {n(admin['missing_positive_coverage_n'])} have positive building coverage, so the pattern is not explained solely by zero coverage. FEMA defines `nonPaymentReasonBuilding` as an administrative reason a building claim closed without payment. The leading coded groups are:

{table('nonpayment_reason_training',cols=['reason_code','official_meaning','missing_payment_records'],head=5)}

*Table 3. Leading nonpayment-reason codes among missing gross-payment training records. Codes retain their leading zeros; official meanings come from the cached FEMA v3 dictionary. Complete coded and absent-reason counts are saved in `nonpayment_reason_training.csv`.*

The administrative pattern provides substantial evidence of closure without payment in the excluded population; it should not be characterized as a random sample of unobserved positive losses. It does not prove that every missing gross payment is zero, nor formally identify the missing-data mechanism. A nonpayment reason also appears in {n(admin['positive_with_reason_n'])} observed positive-payment training records, so that field is not a perfect surrogate for the numeric target. Gross and net payment are distinct published fields. Missing gross amounts are preserved as missing, observed zeros remain distinct, and administrative/payment fields never enter X. The primary estimand remains severity conditional on an observed positive payment. Year, original occupancy and county comparisons—including Sarasota, Manatee and Charlotte—are saved in the training-only `payment_missingness_by_year.csv`, `payment_missingness_by_occupancy.csv` and `payment_missingness_by_county.csv`; year/event composition may confound those descriptive differences.

### Predictor date and coverage quality

Construction dates later than loss produce missing age plus an audit flag. Ages above 200 years also become missing under an explicitly documented uncertainty rule; no plausible value is manufactured by clipping. January 1 construction dates occur in {n(jan1_count)} of {n(jan1_denom)} retained training records ({100*jan1_count/jan1_denom:.2f}%). This repeated day/month is flagged as possible date coarsening, not declared a documented sentinel; deriving a fractional age does not establish day-level precision. `training_quality_summary.csv` and `construction_date_uncertainty.csv` report the training counts and raw repeated-date evidence, including unsupported historical values. The raw construction value `1492-10-12` appears in {n(unusual_date_count)} retained training records and is not a usable construction timestamp; no replacement date is invented. All retained source IDs remain available for review. The 200-year threshold is a project assumption and should be revisited in sensitivity analysis. Immutable raw responses retain all original fields; processed copies contain the documented normalization and flags. Valid negative elevations are not altered; elevations are outside the conservative feature set. Codes documented as sentinels, such as elevationDifference=9999, are not interpreted as physical measurements.

Payment exceeding recorded coverage is a review flag, not an automatic exclusion. NFIP condominium master policies can represent multiple insured units, so a universal single-family payment cap would be inappropriate. Comparisons of paid amounts to coverage must respect occupancy, policyCount and condominium definitions; deductible effects and record administration may also matter. The flags preserve these records pending interpretation. [Official field definitions](https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3).

### Fixed temporal partitions and leakage controls

The date-only windows were fixed before outcome EDA: training 2000–2018, validation 2019–2020 and test 2021–2023. The seed is 42 for reproducible plot sampling and software fixtures; it does not assign claims randomly to dates. The time ordering applies Time Series Deep Learning Final, slide 20, and Week 2 regularization, slides 2–5. Claim IDs, dates and split labels are saved separately from the input matrices.

| Partition | Records | Neural X shape | Target y shape | Classical X shape |
|---|---:|---|---|---|
{shapes}

*Table 4. Matrix orientation follows Week 2 Deep Neural Networks, slides 5–6, with the row-per-claim representation a project adaptation. One row is one retained published record; one column is one normalized continuous predictor, missingness indicator or categorical indicator. Targets are one-dimensional, in 2025 USD. A future Keras regression output may reshape y to (n,1) if needed.*

FEMA documents eventDesignationNumber (EDN) as a catastrophe identifier and FICO as the earlier event/state designation. Both are audited for observed cross-partition overlap; {cs['boundary_event_groups']} group(s) cross the original boundaries, with {cs['boundary_event_embargo_records']} later-partition record(s) embargoed by the predeclared rule. No later observation is moved into training. Source-wide field availability and permissible target-eligibility counts by split are separately saved as `raw_field_availability_by_year.csv` and `target_eligibility_by_split.csv`; they are quality/count checks, not held-out severity distributions or feature–outcome analyses. Quantitative availability by field and split is recorded in `tables/event_field_coverage.csv`; `event_group_inventory.csv` describes the populated groups. For example, the earlier FICO designation is populated for {n(fico_training['populated_valid_records'])} of {n(fico_training['denominator_records'])} positive-payment training records ({fico_training['populated_percent']:.2f}%). The absence of EDN for older records does not imply absence of catastrophes, because FICO is the earlier system. Empty `event_overlap.csv` means no observed overlap among populated verified fields, not proven event independence: noncatastrophe records and missing identifiers remain limitations. `floodEvent` names alone are not used as verified unique identifiers. Shared events and repeated properties can create dependence even when claim IDs are disjoint.

Training alone supplies category vocabularies, rare-level decisions, medians, means and standard deviations. Held-out data receive eligibility, schema, date, count, overlap and finite-transformation checks. Their target distributions, associations, rankings and predictive performance are not examined for development decisions.

### Inflation adjustment and numeric inputs

The official BLS series is **CUUR0000SA0**, CPI-U, U.S. city average, all items, not seasonally adjusted. Published M13 annual-average observations are used for every loss year and for 2025; the 2025 index is {cs['cpi_2025']:.3f}. The formula is **Y₂₀₂₅ = Ynominal × CPI₂₀₂₅ / CPIloss-year**. The same factor rebases building insurance coverage. Original dollar amounts, year CPI, price-year CPI, factor and adjusted amounts are preserved. Series coverage, positive index values and unique yearly factors are asserted. [BLS official API](https://api.bls.gov/publicAPI/v2/timeseries/data/CUUR0000SA0?startyear=2020&endyear=2025&annualaverage=true).

The bulk BLS host returned HTTP 403, so acquisition used the official BLS API. A source caveat is retained: October 2025 is marked unavailable because of the 2025 lapse in appropriations; the published M13 value is accepted as the official annual index, not presented as a locally calculated average of twelve available months. CPI measures general purchasing power rather than building repair cost. Loss-year CPI approximates timing when payments occur later, and using a common 2025 price level is retrospective rebasing rather than operational history reconstruction.

Continuous inputs are building age at loss and inflation-adjusted coverage. A predeclared log1p transform compresses nonnegative coverage scale; the training-only evidence supports this choice: raw skewness is {coverage_evidence['raw_skewness']:.3f}, compared with {coverage_evidence['log1p_skewness']:.3f} after log1p, with median coverage {money(coverage_evidence['median'])} and P99 {money(coverage_evidence['p99'])}. These are distribution diagnostics, not a search using held-out outcomes. See `tables/coverage_transform_evidence.csv`. In preprocessing, negative/nonfinite coverage becomes a missing predictor with flags. Coverage zero is retained and distinguished in QC. Missing numeric values use training medians and explicit missingness indicators. The continuous inputs then use training means and population standard deviations. Constant and all-missing training columns are recorded, with all-missing candidates removed. Categorical candidates with no documented interpretable training values are also removed; foundationType is excluded under this training-only rule because all training values are code 0, which the official dictionary does not define. Scaling applies the graphical normalization lesson in Week 3 optimization, slides 2–3, and the transferable numerical-scaling example in IDC 6200 Slides 1, pp.38–39.

The primary target is unscaled constant-dollar payment. A saved log-target column supports training EDA only. Exponentiating a predicted log payment would not automatically recover E[Y|X], so the primary estimand is not silently changed to a geometric mean.

### Categorical inputs, conservative feature register and saved representations

The retained categorical predictors are {', '.join('`'+c+'`' for c in pm['categorical_features'])}. County codes are validated strings, never continuous quantities. Floors are codes: for example, 3 means three or more floors, 4 means split-level and 5 means manufactured/mobile home. Occupancy and foundation codes are decoded using the official dictionary; foundation code 0 is undocumented/unknown, not an assertion of no foundation. Numbered A/V zones with leading zeros (for example A08) are accepted as the documented numbered-zone family rather than mislabeled unknown. Basement code 0 is explicitly documented as none, and is not merged with missing. Unknown booleans remain distinct from false. No documented not-applicable value is collapsed into absence. The complete source definitions and decoded category labels accompany the code frequencies; unknown values are not silently treated as a valid substantive code. Zone definitions retain the distinction between the map zone used for rating and a current zone that might reflect later map changes.

`preFirmIndicator` is excluded because its official wording ambiguously repeats an after-FIRM definition despite its name; no complementarity is inferred. The clearly defined `postFIRMConstructionIndicator` is retained. A unified register records official definitions or derivations, units, original/modeling types, field-specific timing assumptions, training missingness, transformations and inclusion/exclusion reasons for every raw/cohort-derived field and every encoded/scaled output column. Encoded-column rows identify their source field, category and representation membership; the nine retained source/derived predictors remain separately labeled as included inputs.

### Occupancy comparability across coding eras

A feature-only compatibility audit identified a substantive coding-regime change: Risk Rating 2.0 occupancy codes 11–19 occur in {n(rr2_test_n)} of {n(test_n)} test records ({rr2_test_n/test_n:.2%}), but in {n(train_rr2_n)} training and {n(validation_rr2_n)} validation records. These counts inspect covariate definitions/support, not held-out target distributions, associations or performance. The earlier raw-code encoding merged these categories into a training-all-zero neural input; its input-associated training gradient would be zero, so later activation could introduce an initializer-dependent contribution instead of a learned occupancy effect. Its classical projection supplied the old code-1 reference contribution. Regularization could move those weights but cannot supply observations of the absent occupancy relationship; no neural performance degradation was measured because no model was fitted. Structural checks alone did not establish semantic comparability. This revision fixes that representation before any model training or selection.

The primary occupancy input is now the predeclared common `occupancy_group`: **residential = {{1, 2, 3, 11, 12, 13, 14, 15, 16}}; nonresidential = {{4, 6, 17, 18, 19}}**. This is a project-defined coarse grouping justified by FEMA's descriptions, not an official one-to-one crosswalk. It trades distinctions among single-family, multiunit, mobile-home and condominium records for a common meaning with training support. The original `occupancyType` is retained for audit, source counts and subtype context, but is not supplied directly to X. Subtracting ten from new codes would be invalid: code 14 is residential mobile/manufactured housing, whereas legacy code 4 is nonresidential. `occupancy_code_crosswalk.csv` and `occupancy_codes_by_split.csv` preserve the definitions, mapping and feature-only regime audit. The coarse mapping is fixed from documented meaning, while vocabularies and column support are fitted exclusively on training; the chronological windows remain unchanged. This is a disclosed schema-informed correction, not an outcome-optimized search using the test set. It applies Week 2 regularization, slides 2–5, on distribution mismatch, together with Week 2 Deep Neural Networks, slides 5–6 and 10, on inputs and learned parameters.

### Deterministic unsupported-state policy

Training categories occurring fewer than 50 times are pooled, except protected substantive and availability states. Conceptual states still distinguish missing, documentation-unknown, rare known and truly unseen values. However, **every matrix column that is identically zero in training is removed before exporting the neural representation**, using a training-only support rule. In this run {len(pm['neural_all_zero_drops'])} conceptual columns are omitted; their names and fitted projection are preserved in the manifest and `training_column_support.csv`. The same rule also removes never-active numeric missingness indicators or zero-valued standardized columns. A never-observed categorical state therefore produces a deterministic all-zero block instead of activating an unlearned coefficient. State diagnostics remain distinct outside X in `categorical_state_diagnostics.csv` and the row-level diagnostic Parquet file.

Both common occupancy groups have training support; new two-digit codes now activate their trained semantic group rather than an unsupported raw-code input. For other genuinely unsupported states, the all-zero block is an explicit absence-of-category-contribution fallback, not an estimated unseen-category effect or a guarantee of accurate predictions. The classical view removes a documented reference category and remaining training-constant columns from the supported neural projection; unsupported blocks then use its reference contribution and remain flagged for later model monitoring. The full-conceptual encoder, retained neural indices, classical indices, per-column support and stable output schemas are serialized together. No held-out feature frequencies set the support mask or pooling thresholds, and no held-out outcomes select this policy. Neither representation uses learned categorical embeddings. The training design's rank, dimensions and condition number are saved in `tables/classical_design_audit.csv`; the design including a prospective intercept has rank {int(rank_audit['rank_with_intercept'])} out of {int(rank_audit['columns_with_intercept'])} columns, with condition number {rank_audit['condition_number_with_intercept']:.2f}. This assesses linear-algebra identifiability and does not fit a response model or establish claim independence. The full output schema is saved for each representation, with column names, source predictors, units and dtype.

The allowlist excludes IDs, source timestamps, split/event labels, every other payment/recovery, damage assessments, settlement/payment/recovery dates, nonpayment reasons, current-zone fields, valuation/replacement-cost fields with unverified timing, water depth and flood duration. No broad numeric-column selection can admit the response indirectly. Calendar variables and centered/decomposition summaries are audit/EDA variables only. `artifacts/` stores both preprocessors, training parameters, category labels and output ordering; `tables/output_schema.csv` identifies every column, dtype and unit.

One-hot encoding, missingness flags, CPI adjustment and the row-per-claim adaptation are project-specific applications. The course's time-series dense example uses two Dense(10, ReLU) hidden layers and a single linear output in Build the Model, cells 19–20, with MSE in Train the Model, cells 21–22. Its sequence-window representation is not copied into an unordered claim table. Weights and biases are parameters estimated during later training; layer widths/depth, learning rate, optimizer and batch size are hyperparameter choices (Week 2 Deep Neural Networks, slide 10). Dropout and early stopping (Week 2 part 2 regularization, slides 10–15), minibatches (Week 3 part 2 optimization, slides 2–3), and optimizer/hyperparameter choices (the same deck, slides 9–18) belong to later sections; no claims of training or evaluation are made. Image resizing/augmentation are inapplicable; continuous severity is not a class-imbalance problem and no SMOTE or invented tabular augmentation is used.

## (c) Training-set exploratory data analysis
### Distribution, concentration and feature relationships

The substantive claim-level EDA uses **{n(es['training_n'])} retained training records**, while source-availability panels explicitly use **{n(es['training_universe_n'])} downloaded training-period records**. All numeric summaries use the full applicable cohort. Only dense scatter displays may use a disclosed seed-42 sample. Groups with fewer than 30 records remain visible as count-only labels in the age panel and in complete tables; their medians/IQRs are not presented as detailed comparisons. IQRs describe empirical variation; no unjustified independent-claim confidence intervals or causal interpretations are supplied.

The training mean is {money(y['mean'])}, median {money(y['median'])}, standard deviation {money(y['std'])} and IQR {money(y['iqr'])}. The 99th percentile is {money(y['p99'])} and the maximum {money(y['maximum'])}. Linear/log-scale histograms, ECDF and tail concentration show why a later mean-dollar loss can be dominated by large payments. The full target quantiles, including P75/P90/P95/P99/P99.5, are saved below and in `target_summary.csv`. Legitimate extremes remain in the primary analysis; skewness alone neither determines a conditional likelihood nor guarantees a network advantage.

The largest observed training payment is investigated rather than deleted. The published record reports {int(maximum_review['policyCount'])} insured units and {int(maximum_review['numberOfUnits'])} condominium units, occupancy code {str(maximum_review['occupancyType']).removesuffix('.0')} (more-than-four-unit residential), and condominium code H, officially a high-rise Residential Condominium Building Association Policy (RCBAP). Its nominal payment is {money(maximum_review['amountPaidOnBuildingClaim'])} against nominal recorded building coverage of {money(maximum_review['totalBuildingInsuranceCoverage'])}, a ratio of {maximum_review['payment_to_coverage_ratio']:.3f}. This context helps explain why a single-family coverage ceiling is inappropriate; it does not certify validity or ultimate closure. `tables/extreme_payment_review.csv` retains the twenty largest training payments and all training payment-above-coverage flags, with IDs, policy/occupancy context and explicit retain-for-review decisions. The marginal upper tail therefore reflects heterogeneous insured units and limits as well as damage severity.

{table('target_summary')}

*Table 5. Full-training positive-payment summary, in 2025 USD except n.*

{table('tail_concentration')}

*Table 6. Largest-payment subsets distinguish their share of claim records from their share of total paid dollars. Integer selection uses the saved rule, rather than pretending fractional claims exist.*

The building-age panel now includes a 120–200-year category containing {age_reconciliation['oldest_age_category_n']} records and all {age_reconciliation['missing_age_n']} missing-age records. The actual plotted category counts reconcile to all {n(age_reconciliation['denominator_training_records'])} training records, with maximum observed age {age_reconciliation['maximum_observed_age']:.2f} years; the sparse oldest group is shown as a count-only row, not silently removed by the minimum-group rule. `age_plot_display.csv` records exactly what was plotted.

The figures below integrate annual availability, nominal/real severity, county volume versus severity, coverage and age distributions, occupancy/flood-zone comparisons, numeric associations, field availability over time and payment-to-coverage bunching. Associations are exploratory and noncausal. A county with many claim records need not have high conditional severity, and neither raw count nor severity is an exposure-adjusted probability of flooding. Pearson/Spearman summaries use continuous age, coverage and target variables; numerical category codes and IDs are excluded. Correlations are not model feature importance, and no SHAP or permutation importance is fabricated before a model exists.

### Regular monthly context, smoothing and dependence

The monthly panel has a complete month-start index from January 2000 through December 2018, with period 12 for annual seasonality. This is the pandas counterpart of the R `ts` indexing/frequency concepts in IDC 6200 Slides 2, pp.2 and 7–8. It preserves the claim-level prediction task. Counts refer to published claim records without an insured-property exposure denominator. Positive payment totals grouped by loss month are observed paid-to-date amounts associated with those losses, not cash paid during that month or ultimate economic damage.

The exact cohort, denominator, units and null rules for every monthly series are specified in `tables/monthly_series_dictionary.csv`. Every month records the source-universe count; finite observed-payment count including zeros; positive-payment count; missing/nonfinite/negative states; observed-positive nominal and real sums; mean/median positive severity and contributing n; and whether the observed total is partial. Complete zero-record months may have zero counts and zero observed subtotal; no positive payments means undefined positive mean/median. If payments are all unknown, the subtotal remains undefined under min_count safeguards. Partially observed payments yield explicitly partial subtotals, never a fabricated complete total. `monthly_panel.csv` also distinguishes retained modeling-cohort counts from source positive-payment counts. In this extract, {unknown_payment_months} of 228 months have no finite observed building payments and {partial_months} have partially observed payment totals; these availability gaps do not remove their published-record counts from the count series. There are {zero_count_months} zero-record months, so completeness of counts does not imply completeness of payment totals.

The largest published-record month is {t.get('peak_loss_month','unavailable')}, with {n(t.get('peak_loss_month_count',0))} records. The top three loss months account for {100*t.get('top_three_month_count_share',0):.2f}% of the downloaded training-period records. These values quantify event concentration rather than proving a recurring seasonal effect. Month-of-year boxplots and counts assess a fixed annual pattern while exposing exceptional spikes. Severity boxplots weight each contributing loss month equally, so a low-volume and high-volume month each supply one monthly mean; the seasonal table separately supplies claim-weighted pooled means and medians. Each panel reports the number of contributing months, and the supporting table supplies positive-claim counts. A few hurricanes do not establish a multi-year cycle. This applies IDC 6200 Slides 3, p.2.

The centered 2-by-12 smoother is **Tₜ = zₜ₋₆/24 + (zₜ₋₅ + … + zₜ₊₅)/12 + zₜ₊₆/24**. It uses 13 symmetrically weighted support points and leaves six values undefined at each endpoint. It is not a centered uncorrected 12-point average, whose timestamps have a half-month misalignment. The trailing 12-month average at t uses t−11 through t; a prediction made before month t would need another shift. These are different information sets, and the centered version is ex-post. This follows IDC 6200 Slides 3, pp.11–16, especially p.14, and contrasts with the past-window example in Time Series Deep Learning Final, slides 21–25.

Classical additive decomposition and robust STL use only the complete training **log1p monthly record-count** series with period 12. Counts range from {int(monthly.published_claim_records.min()):,} to {int(monthly.published_claim_records.max()):,} per month, motivating scale compression of catastrophe spikes. No observed count month is zero in this extract; log1p is a consistent nonnegative-count transform that also admits zero in the defined procedure, rather than a claim that zeros were observed. Accordingly, the output components are in transformed count units, not dollar components. For strictly positive multiplicative components the identity log(zₜ)=log(Tₜ)+log(Sₜ)+log(Rₜ) is exact. log1p(count) is a practical alternative when zeros are possible and is not that identity for the original count series. Classical decomposition assumes a fixed seasonal pattern, loses endpoints and can smooth rapid changes; robust STL offers a comparison less influenced by spikes. Python STL uses period=12, seasonal=13 and robust=True, not claimed identical to R defaults. `tables/decomposition_parameters.json` saves all resolved smoothing degrees, windows, jumps and fit settings; reconstruction and endpoint checks accompany both component tables. At the peak source-count month, the classical remainder is {t.get('peak_month_classical_remainder',float('nan')):.3f} log1p-count units and the robust STL remainder is {t.get('peak_month_robust_stl_remainder',float('nan')):.3f}; robust weighting downweights {t.get('stl_robust_downweighted_months_below_half',0)} months below weight 0.5. The larger residual allocation illustrates different treatment of catastrophe spikes, rather than a predictive-accuracy comparison. See IDC 6200 Slides 3, pp.4–7,16,19–23; `classical_components.csv`, `stl_components.csv` and EDA metadata record the actual outputs/settings.

The ACF compares log1p count levels with first differences. Lag-1 values are {t.get('acf_level_lag1',float('nan')):.3f} in levels and {t.get('acf_difference_lag1',float('nan')):.3f} after differencing; corresponding lag-12 values are {t.get('acf_level_lag12',float('nan')):.3f} and {t.get('acf_difference_lag12',float('nan')):.3f}. They are descriptive evidence of temporal structure, not a stationarity test or proof of independence. Shared trends, inflation and autocorrelation can make aggregate dollar relationships misleading, as demonstrated in CPI_GDP_Spurious_Regression, slides 2–5 and 9–11. Its findings for teaching series are not asserted for NFIP. Inflation adjustment does not remove all dependence, and differencing an aggregate series does not imply differencing individual claim payments. Statistical_Forecasting_on_Synthetic_Data_Final.ipynb supplies the implementation patterns: Utilities cell 5, Moving Average cells 25–28, Differencing cells 31–33 and Smoothing cells 42–43 (one-based JSON cell numbers). Those teaching patterns are adapted to observed NFIP months; synthetic values and forecast scores supply no empirical project findings.

Centered smoothers and full-series decomposition components remain EDA outputs outside X. No forecasting model, claim-payment windows or forecast evaluation is introduced.

### Figures and interpretation
'''
    figure_parts=[]
    for c in es['captions']:
        figure_parts.append(f"### Figure {c['figure']}. {c['title']}\n\n![Figure {c['figure']}](../{c['path']})\n\n**Observed:** {c['visible']}\n\n**Prediction relevance:** {c['prediction_relevance']}\n\n**Limitation:** {c['limitation']}\n\n**Later modeling implication:** {c['later_modeling_implication']}\n")
    details+='\n'.join(figure_parts)
    details+=f'''
## Verification, limitations and next stage

The verification log contains {sum(v=='PASS' for v in checks.values())} passing artifact/integrity checks plus explicit design limitations. Unit fixtures separately check missing/zero targets, duplicate-ID conflicts, CPI conversion, train-fitted missing/unseen handling and centered-smoother alignment. Synthetic fixture values never supply empirical findings. The executed notebook rebuilds acquisition validation, cohort construction, preprocessing, EDA and verification in separate stages in a fresh kernel, and its outputs expose shapes, summaries, figures and verification results. All manuscript numbers are inserted from saved summaries and tables; `course_alignment.csv` links actual inspected lessons to implementation evidence.

The principal limitations are conditional positive-payment selection; insured/published-record selection; transaction rather than guaranteed incident-level units; incomplete development/closure evidence; retrospective rather than point-in-time predictors; unverified repeated-property separation; missing event groups; coarse anonymized geography; coarsened occupancy semantics and residual unsupported-state fallback; changing codes/administrative availability; inflation as a general purchasing-power proxy; and temporal changes in storm mix, coverage, reporting and administration. These limits constrain interpretation and later model evaluation. The descriptive results motivate a reserved comparison, not a conclusion that one architecture is best. No claims are made about ultimate loss, uninsured damage, exposure-adjusted risk or causal effects.

| Section 1 requirement | Completed evidence |
|---|---|
| (a) Dataset, domain, real-world problem | Explicit population/unit/estimand, official acquisition/provenance, limitations; report part (a) |
| (b) Missingness, normalization, encoding | Audited cohort/ledger, official CPI, date-derived age, train-only preprocessors, allowlist/register, stable matrices; report part (b) |
| (c) EDA | Full-training distribution/tail/feature/geographic summaries and 14 figures; regular monthly panel, smoothing, decomposition, ACF; report part (c) |

The next project stage can fit and evaluate the traditional benchmark and dense network using these fixed artifacts. Any target transformations, loss functions, regularization, optimizers, batches and early-stopping choices require explicit later justification using training and validation only, with test reserved for a final assessment. A Gamma/log-link distribution is optional actuarial work rather than a retroactive claim about course content.

## Reproduction and evidence index

From the project root, install the pinned environment and run:

```bash
python3 -m pip install -r requirements.txt
python3 -m src.acquire --cached
python3 -m src.pipeline --cached
python3 scripts/run_tests.py
python3 scripts/build_notebook.py
python3 scripts/execute_notebook.py
python3 scripts/audit_delivery.py
```

For a new online acquisition in a separate empty project copy, run `python3 -m src.acquire`; the original frozen snapshot is preserved and a changed source signature is rejected. Cached reproduction requires the local data folder, deliberately excluded from git. Main outputs are `notebooks/section_1.ipynb`, this report and its standalone HTML equivalent, `figures/`, `tables/`, `course_alignment.csv`, `config.json`, `artifacts/preprocessing_manifest.json`, `provenance/manifest.json` and `reports/slide_ready_summary.md`. `materials/course_review.md` documents all supplied course locations and visual review. The original archive and external source limitations are recorded without claiming blocked pages were read.

## Sources and attribution

Official web references are linked beside the claims they support. The source register includes endpoints, cached documentation, retrieval times, statuses and checksums. Local teaching references use exact one-based pages/slides and notebook cell/section locations; the full mapping is `course_alignment.csv`. All twelve required course files were found and inspected, including figure-based normalization and chronological-split material. The broader course archive was inspected and only relevant teaching files extracted; unrelated private or internship material was not imported.

FEMA required attribution: “This product uses the Federal Emergency Management Agency’s OpenFEMA API, but is not endorsed by FEMA. The Federal Government or FEMA cannot vouch for the data or analyses derived from these data after the data have been retrieved from the Agency's website(s).” See [OpenFEMA terms](https://www.fema.gov/about/openfema/terms-conditions). The study is statistical academic research; no attempt is made to reidentify individuals or determine individual benefit eligibility.
'''
    (out/'section_1_report.md').write_text(details)
    body=markdown.markdown(details,extensions=['tables','fenced_code','toc'])
    def embed(m):
        p=(out/m.group(1)).resolve()
        return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"' if p.exists() else m.group(0)
    body=re.sub(r'src="([^"]+\.png)"',embed,body)
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Florida NFIP — Section 1</title><style>
body{margin:0;background:#edf2f4;color:#20333b;font:17px/1.65 Georgia,serif}main{max-width:1080px;margin:32px auto;background:white;padding:56px 64px;box-shadow:0 5px 30px #14323b18}h1,h2,h3{font-family:Arial,sans-serif;line-height:1.25;color:#135c70}h1{font-size:36px;border-bottom:4px solid #dc984f;padding-bottom:22px}h2{margin-top:48px;font-size:26px}h3{margin-top:32px;font-size:21px}a{color:#166c80}img{max-width:100%;height:auto}table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;font:13px/1.5 Arial,sans-serif;margin:24px 0}th,td{border-bottom:1px solid #dbe5e9;text-align:left;padding:9px 12px}th{background:#e7f1f3}code,pre{font:13px/1.5 Menlo,monospace;background:#f2f5f7}pre{padding:18px;overflow:auto}blockquote{border-left:3px solid #dc984f;padding-left:20px}@media print{body{background:white}main{margin:0;box-shadow:none;padding:0}h2,h3{break-after:avoid}img,table{break-inside:avoid}}@media(max-width:700px){main{margin:0;padding:24px}h1{font-size:28px}}
</style></head><body><main>'''+body+'</main></body></html>'
    (out/'section_1_report.html').write_text(page)
    findings=[c['visible'] for c in es['captions'] if c['figure'] in [2,3,5,10,14]]
    slides=f'''# Slide-ready Section 1 summary

## 1. Problem and population
Predict observed positive building-payment severity in Florida, loss years 2000–2023, in constant 2025 dollars. Unit: published NFIP record/transaction. {n(cs['downloaded'])} raw; {n(cs['retained'])} retained. No frequency/premium/ultimate-loss claim.

## 2. Data preparation
Original FEMA v3 full cohort; official BLS CPI; verified count/checksums. Fixed split counts: train {n(cs['splits'].get('train',0))}, validation {n(cs['splits'].get('validation',0))}, test {n(cs['splits'].get('test',0))}. Train-only medians/scaling/vocabularies; {len(pm['feature_names'])} float32 neural columns. IDs and payout/post-loss fields excluded.

## 3. Five empirical findings
'''+ '\n'.join('- '+x for x in findings)+f'''

## 4. Course-based temporal context
Peak month {t.get('peak_loss_month')}: {n(t.get('peak_loss_month_count',0))} source records. Top three months: {100*t.get('top_three_month_count_share',0):.2f}% of training universe. Log1p-count lag1 ACF {t.get('acf_level_lag1',float('nan')):.3f}; first difference {t.get('acf_difference_lag1',float('nan')):.3f}. Correct centered 2x12, classical period12 and robust STL are descriptive and excluded from X.

## 5. Limits and next step
Positive paid-to-date selection; development and retrospective timing; no property identifier; missing event groups; changing codes and coverage. Later compare OLS/Gaussian benchmark and Dense ReLU regression; Gamma/log-link optional. No models trained in Section 1. See report captions and course_alignment.csv for evidence.
'''
    (out/'slide_ready_summary.md').write_text(slides)
