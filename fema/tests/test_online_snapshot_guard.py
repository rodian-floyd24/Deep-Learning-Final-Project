"""Audit regression: online acquisition cannot bless or overwrite frozen state."""
from pathlib import Path
import tempfile,unittest
from src.acquire import guard_online_destination

class SnapshotDestinationTests(unittest.TestCase):
    def test_completed_snapshot_is_rejected_without_mutating_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            prov=Path(tmp)/'provenance';prov.mkdir();page=Path(tmp)/'pages';page.mkdir()
            manifest=prov/'manifest.json';content='{"status":"complete","fingerprint":"original"}'
            manifest.write_text(content)
            with self.assertRaisesRegex(RuntimeError,'Completed frozen snapshot'):guard_online_destination(prov,page)
            self.assertEqual(manifest.read_text(),content)
    def test_orphan_pages_cannot_be_assigned_a_new_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            prov=Path(tmp)/'provenance';prov.mkdir();page=Path(tmp)/'pages';page.mkdir()
            raw=page/'page_000000000.json.gz';raw.write_bytes(b'original bytes')
            with self.assertRaisesRegex(RuntimeError,'Orphan cached pages'):guard_online_destination(prov,page)
            self.assertFalse((prov/'download_checkpoint.json').exists())
            self.assertEqual(raw.read_bytes(),b'original bytes')
    def test_empty_and_checkpointed_partial_destinations_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            prov=Path(tmp)/'provenance';page=Path(tmp)/'pages'
            guard_online_destination(prov,page)
            prov.mkdir();page.mkdir();(prov/'download_checkpoint.json').write_text('{"signature":"verified separately"}')
            (page/'page_000000000.json.gz').write_bytes(b'existing page verified by resume')
            guard_online_destination(prov,page)
