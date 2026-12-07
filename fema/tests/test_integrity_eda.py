"""Independent-review corrections: semantic counts, never synthetic findings."""
import unittest
import numpy as np
import pandas as pd
from src.eda import payment_availability_audit,nonpayment_reason_definitions,age_relationship_summary

DICTIONARY=[{'name':'nonPaymentReasonBuilding','description':
    'TRRP Field: Claim Closed Without Payment Reason - Building\n01 : Claim denied that was less than deductible;\n06 : Not actual flood;\n20 : No demonstrable damage;\n97 : Other;\n99 : Erroneous assignment;'}]

def availability_fixture():
    return pd.DataFrame({'id':range(7),
        'dateOfLoss':pd.to_datetime(['2000-01-01','2000-02-01','2001-01-01','2001-02-01','2001-03-01','2001-04-01','2001-05-01']),
        'amountPaidOnBuildingClaim':[np.nan,np.nan,np.nan,0.,100.,-2.,np.inf],
        'nonPaymentReasonBuilding':['06','97',None,'20','01',None,None],
        'netBuildingPaymentAmount':[0.,0.,0.,0.,100.,-2.,np.nan],
        'amountPaidOnContentsClaim':[np.nan,np.nan,np.nan,np.nan,20.,np.nan,np.nan],
        'amountPaidOnIncreasedCostOfComplianceClaim':[np.nan]*7,
        'mostRecentPaymentDate':[None,None,None,None,'2001-04-01',None,None],
        'totalBuildingInsuranceCoverage':[1000.,1000.,0.,1000.,1000.,1000.,1000.],
        'occupancyType':[1,1,3,1,1,4,3],
        'countyCode':['12115','12081','12015','12115','12115','12081','12015']})

class AdministrativeAvailabilityTests(unittest.TestCase):
    def test_missing_zero_positive_negative_nonfinite_remain_distinct(self):
        source=availability_fixture();before=source.copy(deep=True)
        table,reasons,groups,summary=payment_availability_audit(source,DICTIONARY)
        rows=table.set_index('payment_state')
        self.assertEqual(rows.loc['missing','records'],3)
        self.assertEqual(rows.loc['observed_zero','records'],1)
        self.assertEqual(rows.loc['observed_positive','records'],1)
        self.assertEqual(rows.loc['observed_negative','records'],1)
        self.assertEqual(rows.loc['observed_nonfinite','records'],1)
        self.assertEqual(summary['missing_reason_present_n'],2)
        self.assertAlmostEqual(summary['missing_reason_present_fraction'],2/3)
        self.assertEqual(summary['observed_finite_n'],3)
        self.assertEqual(summary['observed_reason_present_n'],2)
        self.assertEqual(summary['positive_with_reason_n'],1)
        self.assertEqual(summary['missing_net_building_zero_n'],3)
        self.assertEqual(summary['missing_positive_coverage_n'],2)
        self.assertEqual(summary['missing_zero_coverage_n'],1)
        pd.testing.assert_frame_equal(source,before)
        for group in groups.values():
            self.assertEqual(group.source_records.sum(),len(source))
            self.assertEqual(group.missing_payment_records.sum(),3)

    def test_reason_codes_use_official_meanings_without_making_target(self):
        meanings=nonpayment_reason_definitions(DICTIONARY)
        self.assertEqual(meanings['06'],'Not actual flood')
        source=availability_fixture();source.loc[0,'nonPaymentReasonBuilding']='88'
        table,reasons,groups,summary=payment_availability_audit(source,DICTIONARY)
        self.assertEqual(table.set_index('payment_state').loc['missing','nonpayment_reason_undefined_n'],1)
        unknown=reasons.set_index('reason_code').loc['88']
        self.assertFalse(unknown.documented_code)
        self.assertEqual(unknown.official_meaning,'Not defined by cached official dictionary')
        self.assertEqual(summary['missing_n'],3)
        self.assertEqual(summary['positive_with_reason_n'],1)

    def test_administrative_audit_rejects_heldout_dates(self):
        source=availability_fixture();source.loc[0,'dateOfLoss']=pd.Timestamp('2019-01-01')
        with self.assertRaisesRegex(AssertionError,'training-only'):
            payment_availability_audit(source,DICTIONARY)

    def test_missing_reason_definition_is_not_invented(self):
        with self.assertRaisesRegex(ValueError,'definition is required'):
            payment_availability_audit(availability_fixture(),[])

class FullAgeDisplayTests(unittest.TestCase):
    def test_sparse_oldest_and_missing_categories_are_explicitly_displayed(self):
        source=pd.DataFrame({'split':['train']*42,'building_age':[35.]*31+[120.,136.94,200.]+[np.nan]*8,'target_2025':np.arange(42)+1.})
        result=age_relationship_summary(source)
        self.assertEqual(result.n.sum(),len(source))
        self.assertTrue(result.is_displayed.all())
        oldest=result.set_index('age_band').loc['120–200']
        self.assertEqual(oldest.n,3)
        self.assertEqual(oldest.lower_age,120)
        self.assertEqual(oldest.upper_age,200)
        self.assertFalse(oldest.eligible_detailed_comparison_n30)
        self.assertIn('count only',oldest.display_policy)
        self.assertEqual(result.set_index('age_band').loc['Missing','n'],8)

    def test_unprocessed_impossible_age_is_rejected_not_silently_lost(self):
        source=pd.DataFrame({'split':['train'],'building_age':[201.],'target_2025':[100.]})
        with self.assertRaisesRegex(AssertionError,'Cohort age cleaning'):
            age_relationship_summary(source)

if __name__=='__main__':unittest.main()
