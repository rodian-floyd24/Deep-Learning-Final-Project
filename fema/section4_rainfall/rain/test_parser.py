"""Check dates, publication times, trace handling, and rejection of partial reports."""
from datetime import date, datetime, timezone
import gzip
import unittest
from build import CACHE, parse


class BulletinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=gzip.decompress((CACHE/'TPA_2004_2006.txt.gz').read_bytes())
        cls.sample=raw.split(b'\x03')[0]
        assert b'CDUS42 KTBW' in cls.sample

    def test_original_bulletin_crossing_year(self):
        row=parse(self.sample,'TPA')
        self.assertEqual(row[1],date(2003,12,31))
        self.assertEqual(row[2],datetime(2004,1,1,9,28,tzinfo=timezone.utc))
        self.assertEqual(row[2],max(row[3],row[4]))
        self.assertEqual(row[5:7],(0.0,False))

    def test_correction_rejected(self):
        import re
        changed=re.sub(rb'(CDUS42 KTBW \d{6})',rb'\1 CCA',self.sample)
        self.assertIsInstance(parse(changed,'TPA'),str)

    def test_partial_day_rejected(self):
        changed=self.sample.replace(b'YESTERDAY',b'TODAY')
        self.assertEqual(parse(changed,'TPA'),'missing_or_nonfull_total')

    def test_trace_and_missing(self):
        import re
        for token,expected in [(b'T',True),(b'MM',False)]:
            raw=re.sub(rb'(PRECIPITATION \(IN\)\s+YESTERDAY\s+)0\.00',rb'\g<1>'+token,self.sample)
            result=parse(raw,'TPA')
            if expected:
                self.assertEqual(result[5:7],(0.0,True))
            else:
                self.assertEqual(result,'missing_or_nonfull_total')


if __name__=='__main__':
    unittest.main()
