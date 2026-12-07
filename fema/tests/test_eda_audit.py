"""Audit regression fixtures. Synthetic values verify software, never project findings."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.eda import (categorical_display_counts, coverage_transform_evidence,
    make_monthly_panel, monthly_series_dictionary, month_of_year_summary, run_eda, extreme_payment_review)


def universe_fixture():
    # Jan 2000 one payment 100; Jan 2001 three payments 10; Feb 2000 unknown;
    # March observed zero; April negative; all source counts are independently known.
    return pd.DataFrame({'id':range(7),
        'dateOfLoss':pd.to_datetime(['2000-01-01','2001-01-01','2001-01-02','2001-01-03',
                                   '2000-02-01','2000-03-01','2000-04-01']),
        'amountPaidOnBuildingClaim':[100.,10.,10.,10.,np.nan,0.,-5.],
        'inflation_factor':[1.]*7})


class EDAAuditTests(unittest.TestCase):
    def test_categorical_display_does_not_hide_missing_or_undefined(self):
        # >8 legitimate occupancy states force visual pooling. Unavailable states
        # still remain separately visible, and no count is lost or invented.
        values=[]
        for i,code in enumerate([1,2,3,4,6,11,12,13,14,15,16,17,18,19]):
            values.extend([code]*(20-i))
        values.extend([None,99])
        result=categorical_display_counts(pd.Series(values,dtype='object'),'occupancyType')
        self.assertIn('__MISSING__',result)
        self.assertIn('99',result)
        self.assertIn('Other documented codes (display only)',result)
        self.assertEqual(int(result['__MISSING__']),1)
        self.assertEqual(int(result['99']),1)
        self.assertEqual(int(result.sum()),len(values))

    def test_coverage_transform_evidence_uses_only_nonnegative_observed_predictors(self):
        result=coverage_transform_evidence(pd.Series([0.,1.,3.,1e6,np.nan,-1.,np.inf]))
        self.assertEqual(result['denominator_training_records'],7)
        self.assertEqual(result['observed_nonnegative_n'],4)
        self.assertEqual(result['missing_or_invalid_n'],3)
        self.assertEqual(result['observed_zero_n'],1)
        self.assertEqual(result['median'],2.)
        self.assertEqual(result['maximum'],1e6)
        self.assertTrue(np.isfinite(result['raw_skewness']))
        self.assertTrue(np.isfinite(result['log1p_skewness']))

    def test_monthly_observability_status_preserves_empty_unknown_zero_and_negative(self):
        raw=universe_fixture(); train=raw.loc[raw.amountPaidOnBuildingClaim.gt(0)].copy()
        panel=make_monthly_panel(raw,train,source_complete=True)
        self.assertEqual(panel.loc['2000-02-01','observed_positive_total_status'],'no finite observed payments')
        self.assertTrue(pd.isna(panel.loc['2000-02-01','sum_observed_positive_nominal']))
        self.assertEqual(panel.loc['2000-03-01','sum_observed_positive_nominal'],0.)
        self.assertTrue(pd.isna(panel.loc['2000-03-01','mean_positive_nominal']))
        self.assertEqual(panel.loc['2000-04-01','sum_observed_positive_nominal'],0.)
        self.assertEqual(panel.loc['2000-05-01','observed_positive_total_status'],'verified empty source month')
        incomplete=make_monthly_panel(raw,train,source_complete=False)
        self.assertEqual(incomplete.loc['2000-05-01','observed_positive_total_status'],'unknown source completeness')
        self.assertTrue(pd.isna(incomplete.loc['2000-05-01','published_claim_records']))

    def test_monthly_dictionary_covers_every_saved_series(self):
        raw=universe_fixture(); train=raw.loc[raw.amountPaidOnBuildingClaim.gt(0)].copy()
        panel=make_monthly_panel(raw,train,source_complete=True)
        dictionary=monthly_series_dictionary()
        self.assertEqual(set(panel.columns),set(dictionary.field))
        self.assertTrue(dictionary.field.is_unique)
        for col in ['unit','cohort','denominator_or_contributing_n','missing_or_zero_rule','information_set']:
            self.assertTrue(dictionary[col].str.len().gt(0).all())

    def test_month_of_year_equal_month_and_claim_weighted_severity_differ_correctly(self):
        raw=universe_fixture();train=raw.loc[raw.amountPaidOnBuildingClaim.gt(0)].copy()
        panel=make_monthly_panel(raw,train,source_complete=True)
        result=month_of_year_summary(panel,raw)
        # January observations have monthly means 100 and 10; four individual
        # payments have overall mean32.5. This prevents silent weighting changes.
        self.assertEqual(result.loc[1,'mean_monthly_mean_positive_2025'],55.)
        self.assertEqual(result.loc[1,'pooled_mean_positive_2025'],32.5)
        self.assertEqual(result.loc[1,'positive_payment_records'],4)
        self.assertEqual(result.loc[1,'months_with_positive_severity'],2)
        self.assertEqual(result.loc[1,'months_in_index'],19)
        self.assertEqual(result.loc[1,'pooled_median_positive_2025'],10.)

    def test_extreme_review_preserves_observations_and_reports_policy_context(self):
        train=pd.DataFrame({'id':[1,2,3],'split':['train']*3,
            'dateOfLoss':pd.to_datetime(['2004-01-01']*3),'target_2025':[1000.,100.,10.],
            'amountPaidOnBuildingClaim':[500.,50.,5.],
            'totalBuildingInsuranceCoverage':[1000.,40.,100.],
            'coverage_2025':[2000.,80.,200.],'occupancyType':[3,1,4],
            'policyCount':[10,1,1],'numberOfUnits':[10,1,1],
            'condominiumCoverageTypeCode':['L','N','N']})
        original=train.copy(deep=True)
        review,maximum=extreme_payment_review(train,largest_n=1)
        self.assertEqual(set(review.id),{1,2})
        self.assertEqual(maximum['id'],1)
        self.assertEqual(maximum['policyCount'],10)
        self.assertEqual(maximum['payment_to_coverage_ratio'],.5)
        self.assertTrue(review.set_index('id').loc[2,'observed_payment_above_recorded_coverage'])
        pd.testing.assert_frame_equal(train,original)

    def test_eda_rejects_training_label_outside_fixed_training_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            cohort=pd.DataFrame({'id':[1],'split':['train'],'dateOfLoss':['1999-12-31'],
                                 'target_2025':[100.],'amountPaidOnBuildingClaim':[100.]})
            with self.assertRaises(AssertionError):
                run_eda(cohort,cohort,Path(temp),source_complete=True)

if __name__=='__main__':unittest.main()
