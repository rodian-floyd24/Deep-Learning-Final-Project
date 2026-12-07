"""Software fixtures only: no synthetic values enter empirical NFIP findings.
Run from the project root: python3 -m unittest discover -s tests -v
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.cohort import build_cohort
from src.preprocess import ClaimPreprocessor, MISSING, UNKNOWN, canonical
from src.eda import centered_2_by_12, make_monthly_panel

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/'config.json').read_text())


def row(record_id='a', **updates):
    record={
        'id':record_id, 'state':'FL', 'dateOfLoss':'2005-06-15T00:00:00.000Z',
        'yearOfLoss':2005, 'amountPaidOnBuildingClaim':100.0,
        'originalConstructionDate':'1980-01-01T00:00:00.000Z',
        'totalBuildingInsuranceCoverage':1000.0,
        'countyCode':'12115', 'occupancyType':1, 'ratedFloodZone':'AE',
        'numberOfFloorsInTheInsuredBuilding':1, 'foundationType':'1',
        'basementEnclosureCrawlspaceType':0, 'preFirmIndicator':False,
        'postFIRMConstructionIndicator':True, 'elevatedBuildingIndicator':False,
    }
    record.update(updates)
    return record


def fixture_cpi():
    return pd.DataFrame({'year':range(2000,2026),'cpi':[100.0+i for i in range(26)]})


def training_frame():
    n=120
    d=pd.DataFrame({
        'id':[f'train-{i}' for i in range(n)],'split':'train',
        'building_age':np.where(np.arange(n)%3==0,np.nan,10.0+np.arange(n)),
        'coverage_2025':np.where(np.arange(n)%5==0,np.nan,10000.0+100*np.arange(n)),
        'occupancyType':[1]*60+[4]*60,'ratedFloodZone':['AE']*n,
        'countyCode':['12115']*n,'numberOfFloorsInTheInsuredBuilding':[1]*n,
        'elevatedBuildingIndicator':[False]*60+[True]*60,
        'basementEnclosureCrawlspaceType':[0]*n,
        'postFIRMConstructionIndicator':[True]*n,'foundationType':['1']*n,
        'target_2025':np.arange(n,dtype=float)+1,
        'amountPaidOnBuildingClaim':np.arange(n,dtype=float)+1,
        'settlementDate':['2010-01-01']*n,
    })
    return d


class CohortAuditTests(unittest.TestCase):
    def build(self, rows, event_field=None, cpi=None):
        # Each call uses an isolated audit directory rather than touching real artifacts.
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name)
        kept,universe,summary=build_cohort(pd.DataFrame(rows),fixture_cpi() if cpi is None else cpi,root,CONFIG,event_field=event_field)
        return kept,universe,summary,root

    def test_missing_zero_negative_and_nonfinite_targets_are_distinct(self):
        kept,d,summary,root=self.build([
            row('positive',amountPaidOnBuildingClaim=100),
            row('missing',amountPaidOnBuildingClaim=None),
            row('zero',amountPaidOnBuildingClaim=0),
            row('negative',amountPaidOnBuildingClaim=-2),
            row('infinite',amountPaidOnBuildingClaim=np.inf),
        ])
        self.assertEqual(kept.id.tolist(),['positive'])
        reasons=d.set_index('id').first_exclusion_reason.to_dict()
        self.assertEqual(reasons['missing'],'missing_or_unparseable_building_payment')
        self.assertEqual(reasons['zero'],'zero_building_payment')
        self.assertEqual(reasons['negative'],'negative_building_payment')
        self.assertEqual(reasons['infinite'],'nonfinite_building_payment')
        flow=pd.read_csv(root/'tables/cohort_flow.csv')
        self.assertEqual(int(flow.excluded.sum())+summary['retained'],summary['downloaded'])
        self.assertTrue(np.isfinite(kept.target_2025).all())

    def test_exact_copies_removed_but_conflicting_ids_all_quarantined(self):
        duplicate=row('duplicate'); conflict=row('conflict')
        kept,d,summary,root=self.build([
            duplicate,duplicate.copy(),conflict,
            row('conflict',totalBuildingInsuranceCoverage=2000),
            row('same-profile-A'),row('same-profile-B'),
        ])
        self.assertEqual(set(kept.id),{'duplicate','same-profile-A','same-profile-B'})
        self.assertEqual(summary['exact_duplicates'],1)
        self.assertEqual(summary['conflicting_id_records'],2)
        self.assertTrue(d.loc[d.id.eq('conflict'),'first_exclusion_reason'].eq('conflicting_duplicate_identifier_quarantine').all())
        self.assertTrue(kept.id.is_unique)

    def test_cpi_rebases_payment_and_coverage_preserving_originals(self):
        kept,d,summary,root=self.build([row('inflation')])
        result=kept.iloc[0];expected=125.0/105.0
        self.assertAlmostEqual(result.inflation_factor,expected)
        self.assertAlmostEqual(result.target_2025,100*expected)
        self.assertAlmostEqual(result.coverage_2025,1000*expected)
        self.assertEqual(result.amountPaidOnBuildingClaim,100)
        self.assertEqual(result.totalBuildingInsuranceCoverage,1000)

    def test_missing_cpi_year_is_rejected(self):
        with self.assertRaises(AssertionError):
            self.build([row()],cpi=fixture_cpi().query('year != 2005'))

    def test_invalid_dates_and_date_year_disagreement_are_quarantined(self):
        kept,d,summary,root=self.build([
            row('bad-date',dateOfLoss='not-a-date'),
            row('mismatch',yearOfLoss=2004),row('valid')])
        self.assertEqual(kept.id.tolist(),['valid'])
        self.assertEqual(d.set_index('id').loc['bad-date','first_exclusion_reason'],'unusable_loss_date')
        self.assertEqual(d.set_index('id').loc['mismatch','first_exclusion_reason'],'loss_date_year_disagreement_quarantine')

    def test_future_construction_and_invalid_coverage_are_predictor_missing(self):
        kept,d,summary,root=self.build([
            row('future',originalConstructionDate='2010-01-01T00:00:00.000Z'),
            row('bad-coverage',totalBuildingInsuranceCoverage=-1)])
        self.assertEqual(len(kept),2)
        self.assertTrue(kept.set_index('id').loc['future','construction_after_loss'])
        self.assertTrue(pd.isna(kept.set_index('id').loc['future','building_age']))
        self.assertTrue(pd.isna(kept.set_index('id').loc['bad-coverage','coverage_2025']))

    def test_invalid_nonnull_county_remains_distinct_from_source_missing(self):
        source=[row('invalid-county',countyCode='INVALID'),row('missing-county',countyCode=None),row('valid-county',countyCode='12115')]
        kept,d,summary,root=self.build(source)
        values=kept.set_index('id').countyCode
        self.assertEqual(values.loc['invalid-county'],'__UNKNOWN_DOCUMENTATION__')
        self.assertTrue(pd.isna(values.loc['missing-county']))
        self.assertEqual(values.loc['valid-county'],'12115')
        self.assertEqual(canonical(values.loc['invalid-county'],'countyCode'),'__UNKNOWN_DOCUMENTATION__')
        self.assertEqual(canonical(values.loc['missing-county'],'countyCode'),MISSING)
        self.assertEqual(source[0]['countyCode'],'INVALID') # raw fixture is not mutated
        self.assertEqual(len(kept),3)

    def test_date_splits_and_event_embargo_never_move_later_records_to_train(self):
        kept,d,summary,root=self.build([
            row('train',dateOfLoss='2018-12-31T00:00:00.000Z',yearOfLoss=2018,event='shared'),
            row('validation',dateOfLoss='2019-01-01T00:00:00.000Z',yearOfLoss=2019,event='shared'),
            row('test',dateOfLoss='2021-01-01T00:00:00.000Z',yearOfLoss=2021,event='shared'),
            row('independent-val',dateOfLoss='2020-01-01T00:00:00.000Z',yearOfLoss=2020,event='other'),
            row('independent-test',dateOfLoss='2023-12-31T00:00:00.000Z',yearOfLoss=2023,event='another'),
        ],event_field='event')
        self.assertEqual(kept.set_index('id').split.to_dict(),{'train':'train','independent-val':'validation','independent-test':'test'})
        self.assertEqual(summary['boundary_event_embargo_records'],2)
        self.assertEqual(d.set_index('id').loc['validation','split'],'validation')
        self.assertEqual(d.set_index('id').loc['test','split'],'test')
        ids=[set(kept.loc[kept.split.eq(s),'id']) for s in ['train','validation','test']]
        self.assertTrue(all(not ids[i].intersection(ids[j]) for i in range(3) for j in range(i+1,3)))


class PreprocessingTests(unittest.TestCase):
    def test_training_only_fit_missing_and_unseen_are_finite_and_stable(self):
        train=training_frame();pre=ClaimPreprocessor(CONFIG).fit(train)
        names=pre.feature_names.copy();means=pre.scaler.mean_.copy();medians=pre.medians.copy()
        heldout=train.iloc[:2].copy();heldout['split']='test'
        heldout.loc[heldout.index[0],'building_age']=np.nan
        heldout.loc[heldout.index[0],'occupancyType']=14 # valid new-era residential semantics
        heldout.loc[heldout.index[0],'numberOfFloorsInTheInsuredBuilding']=2 # valid code unseen in training
        heldout.loc[heldout.index[1],'occupancyType']=None
        heldout.loc[heldout.index[1],'coverage_2025']=1e12
        X=pre.transform(heldout)
        self.assertEqual(X.shape,(2,len(names)));self.assertEqual(X.dtype,np.float32)
        self.assertTrue(np.isfinite(X).all());self.assertEqual(names,pre.feature_names)
        np.testing.assert_array_equal(means,pre.scaler.mean_)
        pd.testing.assert_series_equal(medians,pre.medians)
        self.assertEqual(X[0,names.index('occupancy_group_residential')],1)
        occupancy=[i for i,name in enumerate(names) if name.startswith('occupancy_group_')]
        floor=[i for i,name in enumerate(names) if name.startswith('numberOfFloorsInTheInsuredBuilding_')]
        self.assertEqual(X[1,occupancy].sum(),0) # unsupported missing state has no untrained coefficient
        self.assertEqual(X[0,floor].sum(),0) # valid unseen floor cannot activate an untrained input
        diagnostics=pre.categorical_diagnostics(heldout).set_index(['id','field'])
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[1],'occupancy_group'),'canonical_state'],MISSING)
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[0],'numberOfFloorsInTheInsuredBuilding'),'pooled_state'],UNKNOWN)
        self.assertFalse(diagnostics.loc[(heldout.id.iloc[0],'numberOfFloorsInTheInsuredBuilding'),'state_supported_in_training'])
        self.assertEqual(X[0,names.index('building_age_missing')],1)
        self.assertAlmostEqual(X[0,names.index('building_age_standardized')],
          (pre.medians['building_age']-pre.scaler.mean_[0])/pre.scaler.scale_[0],places=6)
        expected=pd.DataFrame({'building_age':train.building_age,'coverage_2025':np.log1p(train.coverage_2025)})
        np.testing.assert_allclose(pre.scaler.mean_,expected.fillna(expected.median()).mean().to_numpy())
        self.assertTrue(np.any(pre.transform(train)!=0,axis=0).all())
        self.assertEqual(pre.transform_classical(heldout).shape[1],len(pre.classical_names))

    def test_documentation_unknown_is_distinct_from_valid_unseen_missing_and_false(self):
        train=training_frame();pre=ClaimPreprocessor(CONFIG).fit(train)
        heldout=train.iloc[:4].copy();heldout['split']='validation'
        heldout['occupancyType']=[99,14,None,1]
        heldout['numberOfFloorsInTheInsuredBuilding']=[1,2,1,1]
        heldout['elevatedBuildingIndicator']=['unrecognized',False,None,True]
        X=pre.transform(heldout);names=pre.feature_names
        diagnostics=pre.categorical_diagnostics(heldout).set_index(['id','field'])
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[0],'occupancy_group'),'canonical_state'],'__UNKNOWN_DOCUMENTATION__')
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[1],'occupancy_group'),'canonical_state'],'residential')
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[2],'occupancy_group'),'canonical_state'],MISSING)
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[1],'numberOfFloorsInTheInsuredBuilding'),'pooled_state'],UNKNOWN)
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[0],'elevatedBuildingIndicator'),'canonical_state'],'__UNKNOWN_DOCUMENTATION__')
        self.assertEqual(diagnostics.loc[(heldout.id.iloc[2],'elevatedBuildingIndicator'),'canonical_state'],MISSING)
        elevated=[i for i,name in enumerate(names) if name.startswith('elevatedBuildingIndicator_')]
        self.assertEqual(X[0,elevated].sum(),0)
        self.assertEqual(X[1,names.index('elevatedBuildingIndicator_False')],1)
        self.assertEqual(X[2,elevated].sum(),0)
        self.assertFalse(any(name.endswith(UNKNOWN) or name.endswith('__UNKNOWN_DOCUMENTATION__') for name in names))

    def test_documented_leading_zero_numbered_zones_are_valid(self):
        for prefix in ['A','V']:
            for number in range(1,10):
                code=f'{prefix}{number:02d}'
                self.assertEqual(canonical(code,'ratedFloodZone'),code)
        train=training_frame();train['ratedFloodZone']='A08'
        pre=ClaimPreprocessor(CONFIG).fit(train)
        self.assertIn('A08',pre.seen['ratedFloodZone'])
        self.assertNotIn('__UNKNOWN_DOCUMENTATION__',pre.seen['ratedFloodZone'])
        X=pre.transform(train.iloc[:1])
        self.assertEqual(X[0,pre.feature_names.index('ratedFloodZone_A08')],1)

    def test_wholly_uninterpretable_foundation_is_removed_using_training_only(self):
        train=training_frame();train['foundationType']='0'
        pre=ClaimPreprocessor(CONFIG).fit(train)
        self.assertEqual(canonical('0','foundationType'),'__UNKNOWN_DOCUMENTATION__')
        self.assertIn('foundationType',pre.removed_categories)
        self.assertNotIn('foundationType',pre.categorical)
        self.assertEqual(len(pre.numeric)+len(pre.categorical),9)
        self.assertTrue(all(not name.startswith('foundationType_') for name in pre.feature_names))
        # A future interpretable value must not revive a removed feature.
        heldout=train.iloc[:2].copy();heldout['split']='test';heldout['foundationType']='1'
        X=pre.transform(heldout)
        self.assertEqual(X.shape[1],len(pre.feature_names))
        self.assertTrue(np.isfinite(X).all())

    def test_fit_rejects_heldout_records(self):
        d=training_frame();d.loc[0,'split']='validation'
        with self.assertRaises(AssertionError):ClaimPreprocessor(CONFIG).fit(d)

    def test_all_missing_columns_removed_and_constants_recorded(self):
        d=training_frame();d['building_age']=np.nan;d['foundationType']=None
        pre=ClaimPreprocessor(CONFIG).fit(d)
        self.assertIn('building_age',pre.removed_numeric)
        self.assertIn('foundationType',pre.removed_categories)
        self.assertNotIn('building_age',pre.numeric)
        X=pre.transform(d)
        self.assertTrue(np.isfinite(X).all())
        self.assertTrue(all(not name.startswith('foundationType_') for name in pre.feature_names))
        self.assertTrue(len(pre.classical_dropped_constant)>0)

    def test_explicit_feature_allowlist_excludes_ids_targets_and_settlement(self):
        train=training_frame();pre=ClaimPreprocessor(CONFIG).fit(train)
        allowed={'building_age','coverage_2025','occupancy_group','ratedFloodZone','countyCode',
          'numberOfFloorsInTheInsuredBuilding','elevatedBuildingIndicator',
          'basementEnclosureCrawlspaceType','postFIRMConstructionIndicator','foundationType'}
        self.assertTrue(set(pre.numeric+pre.categorical).issubset(allowed))
        forbidden=['target','amountPaid','settlement','recovery','dateOfLoss','eventDesignation','id_','split']
        self.assertTrue(all(not any(token in name for token in forbidden) for name in pre.feature_names))
        changed=train.copy();changed['id']='changed';changed['target_2025']=1e15
        changed['amountPaidOnBuildingClaim']=-1;changed['settlementDate']='2099-01-01'
        np.testing.assert_array_equal(pre.transform(train),pre.transform(changed))


class TemporalSemanticsTests(unittest.TestCase):
    def test_centered_smoother_impulse_has_exact_alignment_and_endpoint_weights(self):
        index=pd.date_range('2000-01-01',periods=37,freq='MS')
        impulse=pd.Series(0.0,index=index);impulse.iloc[18]=24.0
        smooth=centered_2_by_12(impulse)
        self.assertTrue(smooth.index.equals(index))
        self.assertTrue(smooth.iloc[:6].isna().all())
        self.assertTrue(smooth.iloc[-6:].isna().all())
        # A single month contributes half weight at the six-month boundaries,
        # full weight through the eleven central positions, and none elsewhere.
        self.assertEqual(smooth.iloc[12],1.0)
        self.assertEqual(smooth.iloc[24],1.0)
        np.testing.assert_allclose(smooth.iloc[13:24],2.0)
        self.assertEqual(smooth.iloc[11],0.0)
        self.assertEqual(smooth.iloc[25],0.0)
        self.assertAlmostEqual(float(smooth.sum()),24.0)

    def test_centered_smoother_does_not_fill_unknown_source_month(self):
        series=pd.Series(np.arange(40,dtype=float))
        series.iloc[20]=np.nan
        result=centered_2_by_12(series)
        self.assertTrue(result.iloc[14:27].isna().all())
        self.assertAlmostEqual(result.iloc[13],13.0)
        self.assertAlmostEqual(result.iloc[27],27.0)

    def monthly_fixture(self):
        raw=pd.DataFrame({'id':['missing','zero','positive','missing2'],
            'dateOfLoss':pd.to_datetime(['2000-01-10','2000-02-10','2000-03-10','2000-03-11']),
            'amountPaidOnBuildingClaim':[np.nan,0.0,100.0,np.nan],
            'inflation_factor':[1.2]*4})
        train=raw.loc[raw.id.eq('positive')].copy()
        return raw,train

    def test_monthly_unknown_zero_partial_and_empty_semantics(self):
        raw,train=self.monthly_fixture()
        panel=make_monthly_panel(raw,train,source_complete=True)
        self.assertEqual(len(panel),19*12)
        self.assertEqual(panel.index.freqstr,'MS')
        january=panel.loc['2000-01-01'];february=panel.loc['2000-02-01']
        march=panel.loc['2000-03-01'];april=panel.loc['2000-04-01']
        self.assertEqual(january.published_claim_records,1)
        self.assertTrue(pd.isna(january.sum_observed_positive_nominal))
        self.assertTrue(pd.isna(january.mean_positive_nominal))
        self.assertEqual(february.sum_observed_positive_nominal,0)
        self.assertTrue(pd.isna(february.mean_positive_nominal))
        self.assertEqual(march.sum_observed_positive_nominal,100)
        self.assertEqual(march.sum_observed_positive_2025,120)
        self.assertEqual(march.n_contributing_mean_positive,1)
        self.assertTrue(march.observed_total_is_partial)
        self.assertEqual(april.published_claim_records,0)
        self.assertEqual(april.sum_observed_positive_nominal,0)
        self.assertTrue(pd.isna(april.mean_positive_nominal))
        self.assertEqual(int(panel.published_claim_records.sum()),4)

    def test_unverified_empty_source_month_remains_unknown(self):
        raw,train=self.monthly_fixture()
        panel=make_monthly_panel(raw,train,source_complete=False)
        self.assertTrue(pd.isna(panel.loc['2000-04-01','published_claim_records']))
        self.assertTrue(pd.isna(panel.loc['2000-04-01','sum_observed_positive_nominal']))


if __name__=='__main__':unittest.main()
