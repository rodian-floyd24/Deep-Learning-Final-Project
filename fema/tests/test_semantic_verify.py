"""Independent semantic regressions; fixture amounts never enter empirical findings."""
import copy
import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocess import ClaimPreprocessor
from src.verify import expected_common_occupancy,verify_categorical_semantics,verify_age_display,verify_payment_availability
from src.eda import age_relationship_summary,payment_availability_audit
from test_integrity_eda import availability_fixture,DICTIONARY
from test_pipeline import CONFIG,training_frame


def semantic_fixture():
    train=training_frame()
    train['occupancy_group']=train.occupancyType.map(expected_common_occupancy)
    validation=train.iloc[:3].copy();validation['id']=['val-r','val-n','val-missing'];validation['split']='validation'
    validation['occupancyType']=[11,18,None]
    validation['occupancy_group']=validation.occupancyType.map(expected_common_occupancy)
    test=train.iloc[:9].copy();test['id']=[f'test-{i}' for i in range(9)];test['split']='test'
    test['occupancyType']=range(11,20)
    test['occupancy_group']=test.occupancyType.map(expected_common_occupancy)
    return pd.concat([train,validation,test],ignore_index=True)


class IndependentSemanticVerificationTests(unittest.TestCase):
    def test_independent_grouping_has_correct_mobile_home_and_nonresidential_semantics(self):
        self.assertEqual(expected_common_occupancy(14),'residential')
        self.assertEqual(expected_common_occupancy(4),'nonresidential')
        self.assertEqual(expected_common_occupancy(17),'nonresidential')
        self.assertEqual(expected_common_occupancy(19),'nonresidential')
        self.assertEqual(expected_common_occupancy(None),'__MISSING__')
        self.assertEqual(expected_common_occupancy(99),'__UNKNOWN_DOCUMENTATION__')
    def test_semantic_verifier_checks_era_mapping_and_training_activated_inputs(self):
        cohort=semantic_fixture();pre=ClaimPreprocessor(CONFIG).fit(cohort[cohort.split.eq('train')])
        checks=verify_categorical_semantics(cohort,pre)
        self.assertTrue(checks and all(v=='PASS' for v in checks.values()))
        self.assertTrue(np.any(pre.transform(cohort[cohort.split.eq('train')])!=0,axis=0).all())
    def test_semantic_verifier_rejects_arithmetic_crosswalk_error(self):
        cohort=semantic_fixture();pre=ClaimPreprocessor(CONFIG).fit(cohort[cohort.split.eq('train')])
        wrong=cohort.copy();wrong.loc[wrong.occupancyType.eq(14),'occupancy_group']='nonresidential'
        with self.assertRaisesRegex(AssertionError,'independently specified official-code grouping'):
            verify_categorical_semantics(wrong,pre)
    def test_semantic_verifier_rejects_training_never_active_column_if_reintroduced(self):
        cohort=semantic_fixture();pre=ClaimPreprocessor(CONFIG).fit(cohort[cohort.split.eq('train')])
        zero_index=next(i for i,name in enumerate(pre.full_feature_names) if name in pre.neural_all_zero_drops)
        wrong=copy.deepcopy(pre);wrong.neural_indices.append(zero_index)
        wrong.feature_names.append(wrong.full_feature_names[zero_index])
        with self.assertRaisesRegex(AssertionError,'activation projection fitted exactly on training'):
            verify_categorical_semantics(cohort,wrong)

class IndependentCorrectionEvidenceTests(unittest.TestCase):
    def test_age_verification_rejects_hidden_sparse_oldest_category(self):
        train=pd.DataFrame({'split':['train']*34,'building_age':[35.]*30+[120.,136.94,np.nan,np.nan],
                            'target_2025':np.arange(34,dtype=float)+1})
        display=age_relationship_summary(train)
        display['display_type']=np.where(display.n.ge(30),'median and empirical IQR','count only; sparse group')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'tables').mkdir()
            display.to_csv(root/'tables/age_plot_display.csv',index=False)
            self.assertTrue(all(value=='PASS' for value in verify_age_display(root,train).values()))
            display.loc[display.age_band.ne('120–200')].to_csv(root/'tables/age_plot_display.csv',index=False)
            with self.assertRaisesRegex(AssertionError,'reconcile'):
                verify_age_display(root,train)
    def test_administrative_verification_does_not_allow_missing_to_become_zero(self):
        original=availability_fixture();original['split']='train'
        availability,reasons,groups,summary=payment_availability_audit(original,DICTIONARY)
        cohort=original.loc[pd.to_numeric(original.amountPaidOnBuildingClaim,errors='coerce').gt(0)].copy()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['data/raw','data/processed','tables']:(root/name).mkdir(parents=True)
            original.to_parquet(root/'data/raw/claims.parquet',index=False)
            original.to_parquet(root/'data/processed/audited_universe.parquet',index=False)
            availability.to_csv(root/'tables/payment_availability_training.csv',index=False)
            for field,name in [('loss_year','year'),('occupancyType','occupancy'),('countyCode','county')]:
                groups[field].to_csv(root/f'tables/payment_missingness_by_{name}.csv',index=False)
            self.assertTrue(all(value=='PASS' for value in verify_payment_availability(root,cohort).values()))
            changed=original.copy();changed['amountPaidOnBuildingClaim']=changed.amountPaidOnBuildingClaim.fillna(0)
            changed.to_parquet(root/'data/processed/audited_universe.parquet',index=False)
            with self.assertRaisesRegex(AssertionError,'gross building payments changed'):
                verify_payment_availability(root,cohort)

if __name__=='__main__':unittest.main()
