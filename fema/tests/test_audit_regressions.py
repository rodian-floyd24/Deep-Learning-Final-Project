"""Audit-driven software fixtures; no synthetic values supply empirical findings."""
import copy,gzip,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.acquire import validate_scope_config,validate_cached_page,FILTER,TOP
from src.cohort import build_cohort
from src.preprocess import ClaimPreprocessor,make_register,DERIVED,raw_field_metadata,zone_label
from test_pipeline import CONFIG,training_frame,row,fixture_cpi

class AcquisitionAuditTests(unittest.TestCase):
    def test_frozen_configuration_rejects_different_scope_or_manifest_filter(self):
        self.assertEqual(validate_scope_config(CONFIG,{'filter':FILTER}),FILTER)
        for key,value in [('training_end',2019),('loss_year_end',2024),('price_year',2024),('state','TX')]:
            wrong=copy.deepcopy(CONFIG);wrong[key]=value
            with self.assertRaises(ValueError):validate_scope_config(wrong)
        with self.assertRaises(ValueError):validate_scope_config(CONFIG,{'filter':"state eq 'TX'"})
    def cached_fixture(self,root):
        p=root/'page_000000000.json.gz';rows=[{'id':10}]
        b=json.dumps({'metadata':{'filter':FILTER,'skip':0,'top':TOP,'orderby':'id ASC'},'NfipClaims':rows}).encode()
        p.write_bytes(gzip.compress(b,mtime=0)); sidecar=p.with_name('page_000000000.request.json')
        request={'params':{'$filter':FILTER,'$skip':0,'$top':TOP,'$orderby':'id asc'},'records':1,
                 'file_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'response_sha256':hashlib.sha256(b).hexdigest()}
        sidecar.write_text(json.dumps(request));return p,sidecar,request
    def test_resume_checks_compressed_and_response_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p,s,r=self.cached_fixture(Path(tmp));self.assertEqual(len(validate_cached_page(p,0,1,FILTER)['NfipClaims']),1)
            r['response_sha256']='bad';s.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,'response checksum'):validate_cached_page(p,0,1,FILTER)
    def test_resume_rejects_wrong_sidecar_parameters_or_missing_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p,s,r=self.cached_fixture(Path(tmp));r['params']['$skip']=10000;s.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,'parameters differ'):validate_cached_page(p,0,1,FILTER)
            s.unlink()
            with self.assertRaisesRegex(ValueError,'Missing request provenance'):validate_cached_page(p,0,1,FILTER)
    def test_resume_rejects_edited_container_even_when_gzip_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p,s,r=self.cached_fixture(Path(tmp));p.write_bytes(p.read_bytes()+b'altered')
            with self.assertRaisesRegex(ValueError,'container checksum'):validate_cached_page(p,0,1,FILTER)

class PreprocessingAuditTests(unittest.TestCase):
    def test_all_numeric_columns_missing_still_supports_valid_categories(self):
        d=training_frame();d['building_age']=np.nan;d['coverage_2025']=np.nan
        p=ClaimPreprocessor(CONFIG).fit(d);X=p.transform(d)
        self.assertEqual(p.numeric,[]);self.assertIsNone(p.scaler);self.assertEqual(X.shape[0],len(d));self.assertTrue(np.isfinite(X).all())
    def test_all_categorical_columns_unavailable_still_supports_valid_numeric(self):
        d=training_frame()
        for col in CONFIG['categorical_features']:d[col]=None
        d['occupancyType']=None
        p=ClaimPreprocessor(CONFIG).fit(d);X=p.transform(d)
        self.assertEqual(p.categorical,[]);self.assertIsNone(p.encoder);self.assertEqual(X.shape,(len(d),4));self.assertTrue(np.isfinite(X).all())
    def test_all_predictors_unusable_raises_clear_error(self):
        d=training_frame()
        for col in CONFIG['numeric_features']+CONFIG['categorical_features']:d[col]=None
        d['occupancyType']=None
        with self.assertRaisesRegex(ValueError,'No interpretable predictors'):ClaimPreprocessor(CONFIG).fit(d)
    def test_zone_labels_decode_documented_families_without_changing_validity(self):
        self.assertIn('base flood elevation on FIRM',zone_label('A08'))
        self.assertIn('velocity',zone_label('VE'))
        self.assertIn('does not distinguish',zone_label('X'))
    def test_register_metadata_does_not_treat_numeric_codes_as_measurements(self):
        self.assertEqual(raw_field_metadata('numberOfFloorsInTheInsuredBuilding',{'type':'smallint'}),('category/code or text label (no physical unit)','categorical'))
        self.assertEqual(raw_field_metadata('ficoNumber',{'type':'smallint'})[1],'identifier')
        self.assertIn('hours',raw_field_metadata('floodWaterDuration',{'type':'smallint'})[0])
        self.assertIn('inches',raw_field_metadata('waterDepth',{'type':'smallint'})[0])
        self.assertIn('feet',raw_field_metadata('elevationDifference',{'type':'integer'})[0])
        self.assertEqual(raw_field_metadata('buildingDamageAmount',{'type':'integer'})[0],'nominal USD')

class CohortEvidenceAuditTests(unittest.TestCase):
    def build(self,rows,cpi=None):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);root=Path(temp.name)
        kept,d,s=build_cohort(pd.DataFrame(rows),fixture_cpi() if cpi is None else cpi,root,CONFIG,event_field=None)
        return kept,d,s,root
    def test_invalid_loss_date_remains_unassigned_not_mislabeled_test(self):
        kept,d,s,root=self.build([row('good'),row('invalid',dateOfLoss='not-a-date')])
        self.assertEqual(d.set_index('id').loc['invalid','split'],'unassigned')
        self.assertEqual(kept.id.tolist(),['good'])
    def test_nonfinite_negative_is_not_double_counted_as_finite_negative(self):
        kept,d,s,root=self.build([row('good'),row('neg_inf',amountPaidOnBuildingClaim=-np.inf),row('neg',amountPaidOnBuildingClaim=-1)])
        q=pd.read_csv(root/'tables/data_quality.csv').set_index('check')
        self.assertEqual(q.loc['target_negative','count'],1)
        self.assertEqual(q.loc['target_nonfinite_nonmissing','count'],1)
    def test_cpi_infinity_rejected_as_unusable_official_index(self):
        cpi=fixture_cpi();cpi.loc[cpi.year.eq(2005),'cpi']=np.inf
        with self.assertRaisesRegex(AssertionError,'finite'):self.build([row('good')],cpi)
    def test_uncertain_early_date_flagged_without_claiming_documented_sentinel(self):
        kept,d,s,root=self.build([row('early',originalConstructionDate='1492-10-12T00:00:00.000Z')])
        self.assertEqual(len(kept),1);self.assertTrue(kept.building_age.isna().all())
        evidence=pd.read_csv(root/'tables/construction_date_uncertainty.csv')
        self.assertFalse(evidence.documented_sentinel.any());self.assertEqual(evidence.records.sum(),1)
        q=pd.read_csv(root/'tables/training_quality_summary.csv').set_index('check')
        self.assertEqual(q.loc['construction_1492_10_12_uncertain','count'],1)
    def test_full_register_defines_every_derived_field_instead_of_generic_placeholder(self):
        kept,d,s,root=self.build([row(f'a{i}') for i in range(60)])
        # Building age/coverage are valid, and categorical fit has interpretable values.
        pre=ClaimPreprocessor(CONFIG).fit(kept)
        (root/'tables').mkdir(exist_ok=True)
        dictionary=json.loads((Path(__file__).resolve().parents[1]/'provenance/dictionary.json').read_text())
        make_register(kept,kept,pre,root,dictionary)
        register=pd.read_csv(root/'tables/feature_register.csv').set_index('field')
        self.assertTrue(set(DERIVED)<=set(register.index))
        self.assertFalse(register.official_definition_or_derivation.eq('Derived audit variable').any())
        self.assertFalse(register.unit.eq('unknown/not used').any())
        self.assertIn('calendar year',register.loc['loss_year','unit'])
        self.assertEqual(register.loc['amountPaidOnBuildingClaim','status'],'target source only')
        self.assertIn('Historical extract',register.loc['coverage_2025','availability_timing_assumption'])
        self.assertEqual(register.loc['countyCode','status'],'include')
        self.assertEqual(int(register.status.eq('include').sum()),len(pre.numeric)+len(pre.categorical))
        self.assertEqual(int(register.status.eq('included output column').sum()),len(pre.feature_names))
        outputs=register.loc[register.status.eq('included output column')]
        self.assertEqual(set(outputs.output_index.dropna().astype(int)),set(range(len(pre.feature_names))))
        self.assertEqual(int(outputs.included_classical_output.sum()),len(pre.classical_names))

if __name__=='__main__':unittest.main()
