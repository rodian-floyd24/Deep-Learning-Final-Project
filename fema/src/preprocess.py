"""Train-fitted conservative allowlist, explicit unknown states, stable dense matrices."""
import json, re, platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .cohort import save_table

MISSING='__MISSING__'; UNKNOWN='__UNKNOWN_UNSEEN__'; RARE='__RARE__'; DOCUMENTATION_UNKNOWN='__UNKNOWN_DOCUMENTATION__'
RESIDENTIAL_OCCUPANCY_CODES=frozenset({'1','2','3','11','12','13','14','15','16'})
NONRESIDENTIAL_OCCUPANCY_CODES=frozenset({'4','6','17','18','19'})
OCCUPANCY_GROUPS={**{code:'residential' for code in RESIDENTIAL_OCCUPANCY_CODES},**{code:'nonresidential' for code in NONRESIDENTIAL_OCCUPANCY_CODES}}
CODE_MAPS={
'occupancy_group':{'residential':'Residential use (project-defined common group)','nonresidential':'Nonresidential use (project-defined common group)'},
'occupancyType':{'1':'Single family','2':'2–4 unit residential','3':'More than 4 unit residential','4':'Nonresidential','6':'Nonresidential business','11':'RR2 single family','12':'RR2 residential 2–4 units','13':'RR2 residential 5+ units','14':'RR2 mobile home','15':'RR2 condo association','16':'RR2 residential unit','17':'RR2 nonresidential mobile','18':'RR2 nonresidential building','19':'RR2 nonresidential unit'},
'numberOfFloorsInTheInsuredBuilding':{'1':'One floor','2':'Two floors','3':'Three or more floors','4':'Split level','5':'Manufactured/mobile','6':'Townhouse/rowhouse 3+'},
'basementEnclosureCrawlspaceType':{'0':'None','1':'Finished basement/enclosure','2':'Unfinished basement/enclosure','3':'Crawlspace','4':'Subgrade crawlspace'},
'foundationType':{'1':'Slab','2':'Basement','3':'Crawlspace','4':'Elevated without enclosure: post/pile/pier','5':'Elevated with enclosure: post/pile/pier','6':'Elevated with enclosure: other'}
}
# Exact foundation code labels overwritten from verified official definition if needed.


def canonical(value,field):
    if pd.isna(value) or str(value).strip()=='': return MISSING
    if field.endswith('Indicator'):
        s=str(value).strip().lower()
        if s in ['true','1','1.0']: return 'True'
        if s in ['false','0','0.0']: return 'False'
        return '__UNKNOWN_DOCUMENTATION__'
    s=str(value).strip().removesuffix('.0')
    if field=='occupancy_group':
        if s in {MISSING,DOCUMENTATION_UNKNOWN}: return s
        return s if s in CODE_MAPS['occupancy_group'] else DOCUMENTATION_UNKNOWN
    if field=='countyCode':
        return s if re.fullmatch(r'12\d{3}',s) else '__UNKNOWN_DOCUMENTATION__'
    if field in CODE_MAPS:
        return s if s in CODE_MAPS[field] else '__UNKNOWN_DOCUMENTATION__'
    # Zones are verified separately against dictionary patterns; raw code retained for training vocab.
    if field=='ratedFloodZone':
        valid=bool(re.fullmatch(r'(A|AE|AH|AHB|AO|AOB|A99|A0[1-9]|A[1-9]|A[12][0-9]|A30|AR|ARE|ARH|ARO|ARA|AR/(AE|AH|AO|A|A[1-9]|A[12][0-9]|A30)|B|C|D|X|V|VE|V0[1-9]|V[1-9]|V[12][0-9]|V30)',s))
        return s if valid else '__UNKNOWN_DOCUMENTATION__'
    return s


def protected_category_states(field):
    states={MISSING,DOCUMENTATION_UNKNOWN,'True','False','0'}
    if field=='occupancy_group':states|={'residential','nonresidential'}
    return states


def occupancy_group(value):
    """Predeclared broad use grouping; not an official one-to-one code crosswalk.

    Definitions are from the cached FEMA v3 dictionary. No arithmetic crosswalk
    (such as subtracting ten) or held-out outcome information is used.
    """
    if pd.isna(value) or str(value).strip()=='': return MISSING
    code=str(value).strip().removesuffix('.0')
    if code==MISSING:return MISSING
    return OCCUPANCY_GROUPS.get(code,DOCUMENTATION_UNKNOWN)


def get_feature_series(d,field):
    """Read an allowlisted feature and verify occupancy derivation if supplied."""
    if field=='occupancy_group' and 'occupancyType' in d:
        derived=d['occupancyType'].map(occupancy_group)
        if field in d and not d[field].map(lambda value:canonical(value,field)).eq(derived).all():
            raise ValueError('occupancy_group disagrees with the predeclared raw-code grouping')
        return derived
    return d[field]


def numeric_frame(d, names):
    out=pd.DataFrame(index=d.index)
    for col in names:
        x=pd.to_numeric(d[col],errors='coerce').replace([np.inf,-np.inf],np.nan)
        if col=='coverage_2025':
            x=np.log1p(x.where(x.ge(0)))
        out[col]=x
    return out


class ClaimPreprocessor:
    """Train-supported float32 view with deterministic unsupported-state behavior.

    Conceptual states retain missing/documentation-unknown/unseen distinctions.
    A projection fitted only on training removes *every* all-zero input column,
    so no held-out state can activate an untrained input coefficient. A state
    lacking training support produces an all-zero block for that category;
    diagnostics preserve the distinction outside both predictive matrices.
    """
    def __init__(self, config): self.config=config
    def fit(self,d):
        assert d.split.eq('train').all()
        if 'occupancy_group' in self.config['categorical_features']:
            declared=self.config.get('occupancy_grouping',{})
            for group,expected in [('residential',RESIDENTIAL_OCCUPANCY_CODES),('nonresidential',NONRESIDENTIAL_OCCUPANCY_CODES)]:
                if {str(code) for code in declared.get(group,[])}!=set(expected):
                    raise ValueError('Configured occupancy grouping differs from the documented predeclared semantic mapping')
        self.fit_ids_hash=__import__('hashlib').sha256(','.join(d.id.astype(str)).encode()).hexdigest()
        candidates=self.config['numeric_features']; num=numeric_frame(d,candidates)
        self.numeric=[c for c in candidates if num[c].notna().any()]
        self.removed_numeric=[c for c in candidates if c not in self.numeric]
        num=num[self.numeric]; self.medians=num.median(); imputed=num.fillna(self.medians)
        self.scaler=StandardScaler().fit(imputed) if self.numeric else None
        self.constant=[c for c in self.numeric if imputed[c].nunique()==1]
        self.categorical=[]; self.vocab={}; self.seen={}; self.rare={}
        self.removed_categories=[]; self.source_seen={}
        for col in self.config['categorical_features']:
            values=get_feature_series(d,col)
            states=values.map(lambda value:canonical(value,col));self.source_seen[col]=set(states)
            if states.isin([MISSING,DOCUMENTATION_UNKNOWN]).all():
                self.removed_categories.append(col); continue
            self.categorical.append(col); counts=states.value_counts()
            self.seen[col]=set(counts.index)
            protected=protected_category_states(col)
            self.rare[col]=set(counts[(counts<self.config['rare_min_count'])&~counts.index.isin(protected)].index)
            self.vocab[col]=sorted((self.seen[col]-self.rare[col])|{MISSING,UNKNOWN,RARE,DOCUMENTATION_UNKNOWN})
        categories=self._category_frame(d)
        self.category_training_support={col:set(categories[col]) for col in self.categorical}
        self.encoder=OneHotEncoder(categories=[self.vocab[c] for c in self.categorical],handle_unknown='error',sparse_output=False,dtype=np.float32) if self.categorical else None
        if self.encoder is not None: self.encoder.fit(categories)
        if not self.numeric and not self.categorical: raise ValueError('No interpretable predictors remain after training-only quality rules')
        self.full_feature_names=([f'{col}'+('_log1p_standardized' if col=='coverage_2025' else '_standardized') for col in self.numeric]
                            +[col+'_missing' for col in self.numeric]+(self.encoder.get_feature_names_out(self.categorical).tolist() if self.encoder is not None else []))
        fitted_full=self.transform_full(d)
        self.training_active_mask=np.any(fitted_full!=0,axis=0)
        self.neural_indices=np.flatnonzero(self.training_active_mask).tolist()
        self.neural_all_zero_drops=[name for name,active in zip(self.full_feature_names,self.training_active_mask) if not active]
        self.feature_names=[self.full_feature_names[index] for index in self.neural_indices]
        if not self.feature_names: raise ValueError('No training-active inputs remain after dropping never-active columns')
        self.reference_categories={}; reference_full=[]; start=2*len(self.numeric)
        for col,levels in zip(self.categorical,self.encoder.categories_ if self.encoder is not None else []):
            counts=categories[col].value_counts(); substantive=counts[~counts.index.str.startswith('__')]
            reference=substantive.index[0] if len(substantive) else counts.index[0]
            self.reference_categories[col]=reference;reference_full.append(start+list(levels).index(reference));start+=len(levels)
        full_to_neural={full:neural for neural,full in enumerate(self.neural_indices)}
        reference_neural={full_to_neural[index] for index in reference_full if index in full_to_neural}
        fitted=fitted_full[:,self.neural_indices]
        variable=np.ptp(fitted,axis=0)>0
        self.classical_indices=[index for index in range(len(self.feature_names)) if index not in reference_neural and variable[index]]
        self.classical_names=[self.feature_names[index] for index in self.classical_indices]
        self.classical_dropped_constant=[name for name,changes in zip(self.feature_names,variable) if not changes]
        return self
    def _category_frame(self,d):
        out=pd.DataFrame(index=d.index)
        for col in self.categorical:
            states=get_feature_series(d,col).map(lambda value:canonical(value,col))
            out[col]=states.map(lambda state:RARE if state in self.rare[col] else state if state in self.seen[col] or state in {MISSING,DOCUMENTATION_UNKNOWN} else UNKNOWN)
        return out
    def transform_full(self,d):
        if len(d)==0:return np.empty((0,len(self.full_feature_names)),dtype=np.float32)
        num=numeric_frame(d,self.numeric); missing=num.isna().astype(np.float32)
        scaled=self.scaler.transform(num.fillna(self.medians)) if self.scaler is not None else np.empty((len(d),0))
        categories=self.encoder.transform(self._category_frame(d)) if self.encoder is not None else np.empty((len(d),0))
        full=np.concatenate([scaled,missing.to_numpy(),categories],axis=1).astype(np.float32)
        assert full.shape[1]==len(self.full_feature_names) and np.isfinite(full).all()
        return full
    def transform(self,d):
        projected=self.transform_full(d)[:,self.neural_indices]
        assert projected.shape[1]==len(self.feature_names) and np.isfinite(projected).all()
        return projected
    def transform_classical(self,d): return self.transform(d)[:,self.classical_indices]
    def categorical_diagnostics(self,d):
        pooled=self._category_frame(d);frames=[]
        for col in self.config['categorical_features']:
            canonical_values=get_feature_series(d,col).map(lambda value:canonical(value,col))
            retained=col in self.categorical
            pooled_values=pooled[col] if retained else canonical_values
            supported=pooled_values.isin(self.category_training_support[col]) if retained else pd.Series(False,index=d.index)
            policy=np.where(supported,'supported training state','unsupported state: all-zero category block') if retained else np.repeat('feature removed by training-only quality rule',len(d))
            frames.append(pd.DataFrame({'id':d.id.to_numpy() if 'id' in d else d.index.to_numpy(),'field':col,
                'canonical_state':canonical_values.to_numpy(),'pooled_state':pooled_values.to_numpy(),
                'source_state_seen_in_training':canonical_values.isin(self.source_seen[col]).to_numpy(),
                'feature_retained':retained,'state_supported_in_training':supported.to_numpy(),
                'predictive_policy_state':policy,'split':d.split.to_numpy() if 'split' in d else 'unspecified'}))
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['id','field','canonical_state','pooled_state','source_state_seen_in_training','feature_retained','state_supported_in_training','predictive_policy_state','split'])


def run_preprocessing(d,root,config,dictionary):
    root=Path(root);(root/'data/processed').mkdir(parents=True,exist_ok=True)
    if 'occupancy_group' in config['categorical_features']:
        d=d.copy();d['occupancy_group']=get_feature_series(d,'occupancy_group')
    train=d.loc[d.split.eq('train')]; pre=ClaimPreprocessor(config).fit(train)
    sizes={}
    for split in ['train','validation','test']:
        part=d.loc[d.split.eq(split)]
        X=pre.transform(part); Xc=pre.transform_classical(part)
        y=part.target_2025.to_numpy(dtype=np.float64)
        np.save(root/f'data/processed/X_{split}.npy',X); np.save(root/f'data/processed/X_classical_{split}.npy',Xc)
        np.save(root/f'data/processed/y_{split}.npy',y)
        np.save(root/f'data/processed/id_{split}.npy',part.id.to_numpy())
        sizes[split]={'X':list(X.shape),'y':list(y.shape),'X_classical':list(Xc.shape)}
    # Artifacts and output directories also work in a clean project reproduction.
    (root/'artifacts').mkdir(parents=True,exist_ok=True)
    joblib.dump(pre,root/'artifacts/neural_preprocessor.joblib')
    joblib.dump({'preprocessor':pre,'indices':pre.classical_indices,'intercept':'add intercept at model fit'},root/'artifacts/classical_preprocessor.joblib')
    manifest={'fit_partition':'train','fit_records':len(train),'fit_ids_sha256':pre.fit_ids_hash,'numeric_features':pre.numeric,'categorical_features':pre.categorical,'medians_after_log1p':pre.medians.to_dict(),
              'means':dict(zip(pre.numeric,pre.scaler.mean_ if pre.scaler is not None else [])),'scales':dict(zip(pre.numeric,pre.scaler.scale_ if pre.scaler is not None else [])),
              'full_feature_names':pre.full_feature_names,'neural_indices':pre.neural_indices,'neural_all_zero_drops':pre.neural_all_zero_drops,
              'training_active_mask':pre.training_active_mask.tolist(),'source_category_states_seen':{field:sorted(states) for field,states in pre.source_seen.items()},'category_training_support':{field:sorted(states) for field,states in pre.category_training_support.items()},
              'unsupported_category_policy':config.get('unsupported_category_policy','Drop training-all-zero columns; unsupported categories map to all-zero blocks with diagnostics outside X'),
              'occupancy_grouping':config.get('occupancy_grouping',{}),'diagnostics_file':'data/processed/categorical_state_diagnostics.parquet',
              'feature_names':pre.feature_names,'classical_feature_names':pre.classical_names,'reference_categories':pre.reference_categories,
              'classical_zero_variance_drops':pre.classical_dropped_constant,'vocabularies':pre.vocab,'rare_categories':{k:sorted(v) for k,v in pre.rare.items()},
              'constant_numeric':pre.constant,'all_missing_or_uninterpretable_removed':pre.removed_numeric+pre.removed_categories,
              'shapes':sizes,'nn_dtype':'float32','target_unit':'2025 USD','target_dtype':'float64','libraries':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}}
    (root/'artifacts/preprocessing_manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    lineage=full_output_lineage(pre)
    neural_lineage=[lineage[index] for index in pre.neural_indices]
    classical_lineage=[neural_lineage[index] for index in pre.classical_indices]
    for name,names,items in [('output_schema',pre.feature_names,neural_lineage),('classical_output_schema',pre.classical_names,classical_lineage)]:
        save_table(pd.DataFrame([{'column_index':index,'feature':feature,'dtype':'float32','unit':item[3],
            'source_field':item[0],'source_category':item[1],'transformation':item[2]}
            for index,(feature,item) in enumerate(zip(names,items))]),root,name)
    save_table(pd.DataFrame([{'full_column_index':index,'feature':feature,'source_field':lineage[index][0],
        'source_category':lineage[index][1],'training_ever_active':bool(pre.training_active_mask[index]),
        'included_neural_output':index in set(pre.neural_indices),
        'decision':'retained: activated in training' if pre.training_active_mask[index] else 'removed: zero for every training record; cannot activate an untrained coefficient'}
        for index,feature in enumerate(pre.full_feature_names)]),root,'training_column_support')
    save_category_audits(d,pre,root)
    decisions=[{'decision':'split before fit','implementation':'2000–2018 train / 2019–2020 validation / 2021–2023 test','reason':'chronological prospective stress test'},
      {'decision':'coverage log1p','implementation':'log1p(2025-dollar coverage), then standardize','reason':'predeclared nonnegative monetary scale compression; missing/negative flagged'},
      {'decision':'numeric missingness','implementation':'training median, explicit indicators for each numeric predictor','reason':'retain incomplete claims without imputing target'},
      {'decision':'categories','implementation':'training vocabulary and rare pooling; conceptual missing, documentation-unknown, unseen and rare states; all training-all-zero columns removed from NN','reason':'unsupported categories cannot activate an untrained coefficient; distinctions retained in separate diagnostics'},
      {'decision':'occupancy coding regimes','implementation':'common residential/nonresidential occupancy_group from documented raw-code meanings; raw occupancyType preserved','reason':'project-defined coarse semantic grouping supplies training support for RR2 codes without an arithmetic or purported official one-to-one crosswalk'},
      {'decision':'floors','implementation':'categorical one-hot','reason':'code 4 split-level and 5 mobile home are not ordered floor counts'},
      {'decision':'pre/post FIRM','implementation':'exclude preFirmIndicator; retain postFIRMConstructionIndicator','reason':'official preFirm prose ambiguous; no assumed complementarity'},
      {'decision':'age','implementation':'elapsed days /365.2425; negative or >200 years set predictor missing, flags retained','reason':'uncertainty threshold is project assumption; no invented clipped ages'},
      {'decision':'foundation 0','implementation':'unknown documentation state, not absent foundation','reason':'only 1–6 defined officially'},
      {'decision':'classical representation','implementation':'drop one frequent substantive reference per category, zero-variance columns; add intercept later','reason':'remove redundant/unidentified columns; unsupported blocks are explicitly all zero and do not imply the substantive reference category'},
      {'decision':'outcome','implementation':'unscaled positive payment in 2025 USD; separate nominal and log EDA columns','reason':'preserve mean-dollar estimand; no SMOTE/trimming'},
      {'decision':'image resizing / augmentation','implementation':'not applicable','reason':'structured records; no artificial claims'},
      {'decision':'model fitting','implementation':'none','reason':'dropout early stopping minibatches optimizers reserved for later sections'}]
    save_table(pd.DataFrame(decisions),root,'preprocessing_decisions')
    labels={**CODE_MAPS,'ratedFloodZone':{value:zone_label(value) for value in pre.vocab.get('ratedFloodZone',[])}}
    county_path=root/'data/raw/florida_counties.csv'
    if county_path.exists():
        counties=pd.read_csv(county_path,dtype=str);labels['countyCode']=dict(zip(counties.countyCode,counties.COUNTYNAME))
    (root/'artifacts/category_labels.json').write_text(json.dumps(labels,indent=2))
    make_register(d,train,pre,root,dictionary)
    return pre,manifest


def zone_label(value):
    """Decode official FEMA rated-zone families without inventing a new risk score."""
    s=str(value).strip()
    if s in {MISSING,'<NA>','None','nan'}: return 'Missing source zone'
    if s.startswith('__'): return 'Undocumented/unknown source zone'
    if re.fullmatch(r'A0?[1-9]|A[12][0-9]|A30|AE',s): return 'Special flood hazard; base flood elevation on FIRM'
    if re.fullmatch(r'V0?[1-9]|V[12][0-9]|V30|VE',s): return 'Coastal velocity hazard; base flood elevation on FIRM'
    labels={'A':'Special flood hazard; no base flood elevation on FIRM','V':'Coastal velocity hazard; no base flood elevation on FIRM',
            'AH':'Special flood hazard; shallow ponding','AHB':'Rating code for shallow ponding','AO':'Special flood hazard; sheet flow','AOB':'Rating code for sheet flow',
            'A99':'Special flood hazard; protection zone','B':'Moderate flood hazard from primary water source','C':'Minimal flood hazard from primary water source',
            'X':'Moderate or minimal flood hazard; X alone does not distinguish shaded/unshaded','D':'Possible flood hazard',
            'AR':'Special flood hazard after decertification of protection system','ARE':'Accepted AR-family rating code','ARH':'Accepted AR-family rating code','ARO':'Accepted AR-family rating code','ARA':'Accepted AR-family rating code'}
    if s.startswith('AR/'): return 'Dual AR zone overlapping an existing special flood hazard zone'
    return labels.get(s,'Code not defined by cached official dictionary')


CURRENCY_FIELDS=set('amountPaidOnBuildingClaim amountPaidOnContentsClaim amountPaidOnIncreasedCostOfComplianceClaim totalBuildingInsuranceCoverage totalContentsInsuranceCoverage buildingDamageAmount netBuildingPaymentAmount buildingPropertyValue contentsDamageAmount netContentsPaymentAmount contentsPropertyValue iccCoverage netIccPaymentAmount buildingReplacementCost contentsReplacementCost totalSalvageRecovery totalBldgClaimPmtRecovery totalContentsClaimPmtRecovery totalIccClaimPmtRecovery totalSubrogationRecovery'.split())
IDENTIFIER_FIELDS=set('id eventDesignationNumber ficoNumber nfipRatedCommunityNumber nfipCommunityNumberCurrent reportedZipCode countyCode censusGeoid'.split())
PHYSICAL_UNITS={'elevationDifference':'feet; 9999 is a documented unreported/not-used sentinel','baseFloodElevation':'feet','lowestAdjacentGrade':'feet','lowestFloorElevation':'feet',
                'waterDepth':'inches nominally; official dictionary warns some measurements were in feet','exteriorWaterDepth':'inches','interiorWaterDepth':'inches',
                'floodWaterDuration':'hours','latitude':'degrees latitude, rounded to one decimal','longitude':'degrees longitude, rounded to one decimal',
                'policyCount':'insured units represented by active policy contracts','numberOfUnits':'residential/nonresidential units under condominium master policy','yearOfLoss':'calendar year'}
DERIVED={
 'occupancy_group':('Project-defined common occupancy use: residential {1,2,3,11,12,13,14,15,16}; nonresidential {4,6,17,18,19}; missing/undocumented codes distinguished; raw occupancyType preserved. This is not an official one-to-one crosswalk.','common occupancy category','categorical'),
 'loss_date_invalid':('dateOfLoss cannot be parsed as a usable UTC date, including a missing date','indicator (0/1)','boolean'),
 'loss_year':('Calendar year extracted from parsed dateOfLoss','calendar year','integer'),
 'loss_year_disagrees':('Parsed loss year differs from numeric source yearOfLoss','indicator (0/1)','boolean'),
 'split':('Date-only partition: 2000–2018 train, 2019–2020 validation, 2021–2023 test; otherwise unassigned','partition label','categorical'),
 'first_exclusion_reason':('First applicable cohort exclusion in the declared sequential eligibility rules; empty if retained','reason label','categorical'),
 'construction_date_invalid':('Nonmissing originalConstructionDate cannot be parsed in the supported date representation','indicator (0/1)','boolean'),
 'construction_after_loss':('Parsed originalConstructionDate is later than parsed dateOfLoss','indicator (0/1)','boolean'),
 'age_uncertain_gt200':('Computable elapsed building age exceeds configured maximum_supported_age (200 years)','indicator (0/1)','boolean'),
 'construction_january1':('Parsed construction date has month 1 and day 1; flags possible date coarsening, not a documented sentinel','indicator (0/1)','boolean'),
 'building_age':('Elapsed days between loss and construction /365.2425; negative or over-200-year ages made missing','years','continuous'),
 'coverage_invalid':('Numeric building coverage is negative or nonfinite, with missing original coverage kept separately','indicator (0/1)','boolean'),
 'coverage_zero':('Observed numeric totalBuildingInsuranceCoverage equals zero','indicator (0/1)','boolean'),
 'cpi_loss_year':('Official CUUR0000SA0 annual-average M13 CPI for parsed loss year','CPI index, 1982–1984=100','continuous'),
 'cpi_2025':('Official CUUR0000SA0 annual-average M13 CPI for configured price year 2025','CPI index, 1982–1984=100','continuous'),
 'inflation_factor':('cpi_2025 / cpi_loss_year','dimensionless ratio','continuous'),
 'target_2025':('Nominal amountPaidOnBuildingClaim multiplied by inflation_factor; primary unscaled response','2025 USD','continuous response'),
 'log_target_2025':('Natural log of positive target_2025, EDA only; not an alternative conditional-mean estimand','log of payment numerically expressed in 2025 USD','continuous audit'),
 'coverage_2025':('Valid nonnegative totalBuildingInsuranceCoverage multiplied by inflation_factor','2025 USD','continuous'),
 'payment_exceeds_coverage':('Numeric building payment exceeds finite nonnegative recorded building coverage; review only','indicator (0/1)','boolean'),
 'county_invalid':('County value is missing, fails five-digit Florida FIPS structure or is absent from official Census Florida county list','indicator (0/1)','boolean'),
 'firm_indicator_agreement_review':('Both preFirmIndicator and postFIRMConstructionIndicator are reported and agree; descriptive audit only because pre-FIRM prose is ambiguous','indicator (0/1)','boolean')}


def raw_field_metadata(col,record):
    typ=record.get('type',record.get('Type','not specified in official dictionary'))
    if typ=='boolean': return 'indicator (true/false; unknown distinct)','boolean'
    if typ in ['date','datetime']: return 'calendar date/time; UTC where specified','date'
    if col in CURRENCY_FIELDS:return 'nominal USD','continuous monetary'
    if col in IDENTIFIER_FIELDS:return 'identifier/code (no physical unit)','identifier'
    if col in PHYSICAL_UNITS:return PHYSICAL_UNITS[col], 'count' if col in ['policyCount','numberOfUnits'] else 'continuous' if col!='yearOfLoss' else 'calendar index'
    if col=='state':return 'two-character state postal abbreviation','categorical'
    # All remaining source fields are textual or administrative categorical codes;
    # coded numeric fields are not interpreted as a physical measurement.
    if typ in ['text','smallint']:return 'category/code or text label (no physical unit)','categorical'
    return 'physical unit not explicitly specified in cached official dictionary', 'audit variable'


def timing_statement(col,included):
    structure={'occupancy_group':'project-defined common insured residential/nonresidential use','occupancyType':'insured use/occupancy','ratedFloodZone':'map zone used for policy rating','countyCode':'coarsened county designation',
      'numberOfFloorsInTheInsuredBuilding':'policy building-layout code','elevatedBuildingIndicator':'structural elevation indicator',
      'basementEnclosureCrawlspaceType':'building basement/enclosure descriptor','postFIRMConstructionIndicator':'construction/map-era indicator',
      'foundationType':'structural foundation descriptor','originalConstructionDate':'construction date','building_age':'structure age at the loss date',
      'totalBuildingInsuranceCoverage':'policy building coverage','coverage_2025':'inflation-rebased policy building coverage'}
    if col in structure:
        return f"Intended information class: {structure[col]}, a structure/policy descriptor rather than an adjuster-measured payout. Historical extract values can be revised; their exact version at notification is unverified. Retrospective use only." + (' Candidate excluded by documented training quality/timing decision.' if col not in included else '')
    if col in CURRENCY_FIELDS or any(token in col.lower() for token in ['payment','recovery','damage','replacementcost','propertyvalue','nonpayment']):
        return 'Outcome/claims-administration value or assessment; pre-outcome availability not established; excluded from X.'
    if col in ['floodZoneCurrent','nfipCommunityNumberCurrent']:return 'Current designation may reflect updates after the loss; excluded from conservative X.'
    if col in ['waterDepth','exteriorWaterDepth','interiorWaterDepth','floodWaterDuration','causeOfDamage','floodCharacteristicsIndicator']:
        return 'Flood-event/post-loss assessment; unsuitable for the intended conservative notification information set; excluded from X.'
    if col in IDENTIFIER_FIELDS or col in ['dateOfLoss','yearOfLoss','loss_year','split','asOfDate','floodEvent']:
        return 'Record, snapshot, date or grouping metadata used for audit/partitioning only; not supplied to X.'
    if col in DERIVED:return 'Derived quality, price-adjustment or response metadata; not a prediction input unless explicitly included.'
    return 'Not part of the conservative allowlist; historical timing is not independently verified and no predictive availability is assumed.'


def make_register(d,train,pre,root,dictionary):
    definitions={r.get('name',r.get('Name','')):r for r in dictionary} if isinstance(dictionary,list) else dictionary
    included=set(pre.numeric+pre.categorical);rows=[]
    if 'occupancy_group' in included and 'occupancy_group' not in d:
        d=d.assign(occupancy_group=get_feature_series(d,'occupancy_group'))
        train=train.assign(occupancy_group=get_feature_series(train,'occupancy_group'))
    for col in d:
        record=definitions.get(col,{})
        if col in definitions:
            definition=record.get('description',record.get('Description','Official definition not available'))
            unit,model_type=raw_field_metadata(col,record)
            original_type=record.get('type',record.get('Type','not specified'))
            source='https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3 ; field '+col
        else:
            if col not in DERIVED:raise ValueError(f'Derived field lacks explicit register definition: {col}')
            definition,unit,model_type=DERIVED[col];original_type='derived '+str(d[col].dtype)
            source='src/cohort.py audit/derivation; config.json; BLS CUUR0000SA0 M13' if col.startswith('cpi') or col in ['inflation_factor','target_2025','coverage_2025'] else 'src/cohort.py; config.json (project-specific derivation)'
        status='include' if col in included else 'exclude';transform='not in X';reason='Outside conservative predictor allowlist'
        if col in pre.categorical: model_type='categorical';transform='canonical states, training vocabulary and rare pooling, one-hot';reason='Documented structure/policy category; retrospective timing limitation disclosed'
        if col in pre.numeric: model_type='continuous';transform='training median + missing indicator; '+('log1p then ' if col=='coverage_2025' else '')+'training standardization';reason='Conservative continuous predictor; retrospective timing limitation disclosed'
        if col in DERIVED and col not in included:status='audit-only';reason='Quality, price metadata or response derivation; excluded from X'
        if col not in included and (col in IDENTIFIER_FIELDS or col in ['split','dateOfLoss','yearOfLoss','loss_year','asOfDate','floodEvent']):status='audit-only';reason='Identifier, grouping, snapshot or split metadata; excluded from X'
        if col=='occupancyType':status='source for included derived feature';transform='predeclared semantic grouping to occupancy_group; original code never enters X';reason='Preserve original code and coding-regime audit; detailed old/new categories do not have an official one-to-one crosswalk'
        if col=='preFirmIndicator':reason='Official prose ambiguously repeats an after-FIRM definition; do not infer complementarity'
        if col=='floodZoneCurrent':reason='Current map may postdate loss; use only the rated map category in the retrospective core'
        if col in pre.removed_categories:reason='No documented interpretable value observed in training; removal decided from training quality alone'
        if col=='originalConstructionDate':status='source for included derived feature';transform='date parsing and building_age derivation; raw date not in X';reason='Source for age; invalid/future/uncertain dates become unavailable age with flags'
        if col=='totalBuildingInsuranceCoverage':status='source for included derived feature';transform='CPI rebase to coverage_2025 then train-fitted numeric preprocessing';reason='Original coverage retained; adjusted value enters X'
        if col in ['amountPaidOnBuildingClaim','target_2025','log_target_2025']:status='target source only' if col=='amountPaidOnBuildingClaim' else 'response / EDA only';reason='Supervised response source or transformation; never in X'
        if col=='occupancy_group':source='FEMA v3 occupancyType dictionary definitions; config.json occupancy_grouping; project-specific semantic grouping'
        missing=train[col].isna().mean()
        unknown=0
        if col in pre.config['categorical_features']:
            state=train[col].map(lambda x:canonical(x,col));missing=state.eq(MISSING).mean();unknown=int(state.eq('__UNKNOWN_DOCUMENTATION__').sum())
        rows.append({'field':col,'official_definition_or_derivation':definition,'unit':unit,'original_type':original_type,'modeling_type':model_type,
                     'availability_timing_assumption':timing_statement(col,included),'training_missing_count':int(round(missing*len(train))),
                     'training_denominator':len(train),'training_missing_pct':100*missing,'training_documentation_unknown_count':unknown,
                     'status':status,'transformation':transform,'reason':reason,'source_reference':source,
                     'source_field':col,'output_index':None,'source_category':None,'included_neural_output':False,'included_classical_output':False,'classical_output_index':None})
    append_output_register(rows,train,pre)
    save_table(pd.DataFrame(rows),root,'feature_register')


def full_output_lineage(pre):
    """Conceptual numeric/missingness/category columns before support projection."""
    lineage=[]
    for field in pre.numeric:
        lineage.append((field,None,'Standardize training-median-imputed '+('log1p('+field+')' if field=='coverage_2025' else field)+' with training mean and standard deviation','standard deviations','continuous standardized'))
    for field in pre.numeric:
        lineage.append((field,None,'Indicator that numeric '+field+' was missing or unusable before imputation','indicator (0/1)','missingness indicator'))
    for field in pre.categorical:
        for category in pre.vocab[field]:
            label=zone_label(category) if field=='ratedFloodZone' else CODE_MAPS.get(field,{}).get(category,category)
            lineage.append((field,category,'One-hot indicator for canonical/training-pooled state '+str(category)+' ('+str(label)+')','indicator (0/1)','categorical indicator'))
    assert len(lineage)==len(pre.full_feature_names)
    return lineage


def append_output_register(rows,train,pre):
    """Record retained and dropped conceptual columns with exact projection lineage."""
    lineage=full_output_lineage(pre)
    full_to_neural={full:neural for neural,full in enumerate(pre.neural_indices)}
    classical_lookup={neural:classical for classical,neural in enumerate(pre.classical_indices)}
    for full,(name,(field,category,definition,unit,model_type)) in enumerate(zip(pre.full_feature_names,lineage)):
        neural=full_to_neural.get(full);retained=neural is not None
        rows.append({'field':name,'official_definition_or_derivation':definition,'unit':unit,'original_type':'derived float32 conceptual matrix column',
            'modeling_type':model_type,'availability_timing_assumption':timing_statement(field,set(pre.numeric+pre.categorical)),
            'training_missing_count':0,'training_denominator':len(train),'training_missing_pct':0.0,
            'training_documentation_unknown_count':0,'status':'included output column' if retained else 'dropped never-active output column',
            'transformation':definition+'; cast float32; '+('retain training-active projection' if retained else 'remove: zero in all training rows'),
            'reason':'Training-only support projection prevents never-active input coefficients from being activated at inference',
            'source_reference':'src/preprocess.py; artifacts/preprocessing_manifest.json; source field register row '+field,
            'source_field':field,'output_index':neural,'full_output_index':full,'source_category':category,'included_neural_output':retained,
            'included_classical_output':retained and neural in classical_lookup,'classical_output_index':classical_lookup.get(neural)})


def save_category_audits(d,pre,root):
    """Feature-only coding-shift/support evidence; never reads target magnitudes."""
    dictionary_url='https://www.fema.gov/openfema-data-page/nfip-redacted-claims-v3'
    crosswalk=[{'raw_occupancy_code':code,'official_description_paraphrase':CODE_MAPS['occupancyType'][code],
        'occupancy_group':group,'mapping_status':'Project-defined coarse grouping, not an official one-to-one crosswalk',
        'source':dictionary_url,'training_or_outcome_fit':'predeclared from source meanings; no outcome fitting'}
        for code,group in sorted(OCCUPANCY_GROUPS.items(),key=lambda pair:int(pair[0]))]
    save_table(pd.DataFrame(crosswalk),root,'occupancy_code_crosswalk')
    code_data=pd.DataFrame({'split':d.split,'raw_occupancy_code':d.occupancyType.map(lambda value:MISSING if pd.isna(value) else str(value).strip().removesuffix('.0')),
                           'occupancy_group':d.occupancyType.map(occupancy_group)})
    observed=code_data.groupby(['split','raw_occupancy_code'],dropna=False).size()
    codes=sorted(set(OCCUPANCY_GROUPS)|set(code_data.raw_occupancy_code),key=lambda code:(not code.isdigit(),int(code) if code.isdigit() else code))
    splits=[split for split in ['train','validation','test'] if split in set(d.split)]
    grid=pd.MultiIndex.from_product([splits,codes],names=['split','raw_occupancy_code'])
    counts=observed.reindex(grid,fill_value=0).rename('records').reset_index()
    counts['occupancy_group']=counts.raw_occupancy_code.map(occupancy_group)
    totals=d.groupby('split').size();counts['denominator_split_records']=counts.split.map(totals)
    counts['percent_split_records']=100*counts.records/counts.denominator_split_records
    counts['audit_scope']='Feature/schema compatibility only; no held-out outcome distributions or associations'
    save_table(counts,root,'occupancy_codes_by_split')
    diagnostics=pre.categorical_diagnostics(d)
    diagnostics.to_parquet(Path(root)/'data/processed/categorical_state_diagnostics.parquet',index=False)
    keys=['split','field','canonical_state','pooled_state','source_state_seen_in_training','feature_retained','state_supported_in_training','predictive_policy_state']
    summary=diagnostics.groupby(keys,dropna=False).size().rename('records').reset_index()
    summary['denominator_split_records']=summary.split.map(totals)
    summary['percent_split_records']=100*summary.records/summary.denominator_split_records
    save_table(summary,root,'categorical_state_diagnostics')
