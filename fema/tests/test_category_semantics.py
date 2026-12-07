"""Semantic-category regressions. Synthetic fixtures never supply project findings."""
import copy
import unittest
import numpy as np
from test_pipeline import CONFIG,training_frame
from src.preprocess import (ClaimPreprocessor,occupancy_group,get_feature_series,
    RESIDENTIAL_OCCUPANCY_CODES,NONRESIDENTIAL_OCCUPANCY_CODES,
    MISSING,DOCUMENTATION_UNKNOWN,UNKNOWN)


def fit_frame():
    d=training_frame()
    # Include both common groups without relying on held-out source observations.
    d['occupancyType']=[1]*80+[4]*40
    return d


class CommonOccupancySemanticsTests(unittest.TestCase):
    def test_predeclared_mapping_uses_meanings_not_arithmetic(self):
        for code in [1,2,3,11,12,13,14,15,16]: self.assertEqual(occupancy_group(code),'residential')
        for code in [4,6,17,18,19]: self.assertEqual(occupancy_group(code),'nonresidential')
        self.assertEqual(occupancy_group(14),'residential')
        self.assertNotEqual(occupancy_group(14),occupancy_group(4))
        self.assertEqual(occupancy_group(None),MISSING)
        self.assertEqual(occupancy_group(99),DOCUMENTATION_UNKNOWN)

    def test_all_official_new_codes_have_training_supported_common_categories(self):
        train=fit_frame();pre=ClaimPreprocessor(CONFIG).fit(train)
        held=train.iloc[:9].copy();held['split']='test';held['occupancyType']=range(11,20)
        canonical=get_feature_series(held,'occupancy_group')
        self.assertTrue(set(canonical)<=pre.category_training_support['occupancy_group'])
        X=pre.transform(held);names=pre.feature_names
        self.assertNotIn('occupancyType',pre.categorical)
        residential=names.index('occupancy_group_residential');nonresidential=names.index('occupancy_group_nonresidential')
        for i,code in enumerate(range(11,20)):
            self.assertEqual(X[i,residential],float(str(code) in RESIDENTIAL_OCCUPANCY_CODES))
            self.assertEqual(X[i,nonresidential],float(str(code) in NONRESIDENTIAL_OCCUPANCY_CODES))
        self.assertTrue(np.isfinite(X).all())
        # Nonresidential RR2 codes do not silently inherit the residential reference effect.
        Xc=pre.transform_classical(held)
        column=pre.classical_names.index('occupancy_group_nonresidential')
        np.testing.assert_array_equal(Xc[:,column],[0,0,0,0,0,0,1,1,1])

    def test_supplied_derived_group_must_match_preserved_raw_code(self):
        d=fit_frame();d['occupancy_group']=d.occupancyType.map(occupancy_group)
        d.loc[0,'occupancy_group']='nonresidential'
        with self.assertRaisesRegex(ValueError,'disagrees'):ClaimPreprocessor(CONFIG).fit(d)

    def test_unknown_missing_and_unseen_are_distinct_outside_predictive_inputs(self):
        train=fit_frame();train['countyCode']='12115'
        pre=ClaimPreprocessor(CONFIG).fit(train)
        held=train.iloc[:3].copy();held['split']='validation';held['countyCode']=[None,'BAD','12001']
        X=pre.transform(held)
        indices=[i for i,name in enumerate(pre.feature_names) if name.startswith('countyCode_')]
        np.testing.assert_array_equal(X[:,indices],0)
        diag=pre.categorical_diagnostics(held);county=diag.loc[diag.field.eq('countyCode')]
        self.assertEqual(county.canonical_state.tolist(),[MISSING,DOCUMENTATION_UNKNOWN,'12001'])
        self.assertEqual(county.pooled_state.tolist(),[MISSING,DOCUMENTATION_UNKNOWN,UNKNOWN])
        self.assertFalse(county.state_supported_in_training.any())
        self.assertTrue(county.predictive_policy_state.eq('unsupported state: all-zero category block').all())

    def test_every_exported_neural_column_activated_in_training_and_projection_is_fixed(self):
        train=fit_frame();pre=ClaimPreprocessor(CONFIG).fit(train)
        X=pre.transform(train)
        self.assertTrue(np.any(X!=0,axis=0).all())
        self.assertEqual(pre.feature_names,[pre.full_feature_names[i] for i in pre.neural_indices])
        full=pre.transform_full(train)
        np.testing.assert_array_equal(X,full[:,pre.neural_indices])
        before=(pre.neural_indices.copy(),pre.feature_names.copy(),copy.deepcopy(pre.vocab))
        held=train.iloc[:1].copy();held['split']='test';held['occupancyType']=99;held['countyCode']='12001'
        transformed=pre.transform(held)
        self.assertEqual(transformed.shape[1],X.shape[1])
        self.assertEqual(before,(pre.neural_indices,pre.feature_names,pre.vocab))

    def test_never_observed_numeric_missing_indicator_cannot_activate_at_inference(self):
        train=fit_frame();train['coverage_2025']=10000+np.arange(len(train))*100
        pre=ClaimPreprocessor(CONFIG).fit(train)
        self.assertIn('coverage_2025_missing',pre.neural_all_zero_drops)
        self.assertNotIn('coverage_2025_missing',pre.feature_names)
        held=train.iloc[:1].copy();held['coverage_2025']=np.nan
        self.assertTrue(np.isfinite(pre.transform(held)).all())

    def test_removed_uninterpretable_feature_remains_diagnostic_not_predictive(self):
        train=fit_frame();train['foundationType']='0';pre=ClaimPreprocessor(CONFIG).fit(train)
        diag=pre.categorical_diagnostics(train.iloc[:1]);foundation=diag.loc[diag.field.eq('foundationType')].iloc[0]
        self.assertTrue(foundation.source_state_seen_in_training)
        self.assertFalse(foundation.feature_retained)
        self.assertFalse(foundation.state_supported_in_training)
        self.assertEqual(foundation.predictive_policy_state,'feature removed by training-only quality rule')
