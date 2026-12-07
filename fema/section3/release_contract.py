"""Identify the exact released files and independently replay the Section 1 verifier."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

RELEASE = 'FEMA_NFIP_Section_1_verified_modeling_artifacts'
ARCHIVE_SHA = '6c77c73be7fdbf45a03d6ea038aba641bb1a20399682ef3f61c2d6f234237dc1'
SPLITS = {'train': (98832, 2000, 2018), 'validation': (7805, 2019, 2020), 'test': (46414, 2021, 2023)}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def release_hashes(root):
    entries = (root / 'SHA256SUMS').read_text().splitlines()
    return {rel: sha(root / rel) for _, rel in (line.split('  ', 1) for line in entries)} | {'SHA256SUMS': sha(root / 'SHA256SUMS')}


def verify_release(root, archive, receipt_path, out):
    receipt = json.loads(receipt_path.read_text())
    if sha(archive) != ARCHIVE_SHA or receipt['archive_sha256'] != ARCHIVE_SHA:
        raise ValueError('Archive or receipt differs from the verified handoff')
    with ZipFile(archive) as bundle:
        prefix = RELEASE + '/'
        inventory = bundle.namelist()
        if len(inventory) != len(set(inventory)) or len(inventory) != receipt['extracted_payload_files']:
            raise ValueError('Archive inventory differs from the receipt')
        if any(not name.startswith(prefix) for name in inventory):
            raise ValueError('Unexpected archive prefix')
        official = bundle.read(prefix + 'SHA256SUMS')
        if official != (root / 'SHA256SUMS').read_bytes():
            raise ValueError('Extracted checksum manifest differs from the archive')
    actual = release_hashes(root)
    expected = {name: digest for digest, name in (line.split('  ', 1) for line in official.decode().splitlines())}
    expected['SHA256SUMS'] = receipt['payload_manifest_sha256']
    if actual != expected or {prefix + key for key in actual} != set(inventory):
        raise ValueError('Extracted payload differs from its trusted inventory')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(receipt_path, out / 'release_receipt.json')
    write_json(out / 'source_hashes.json', actual)
    write_json(out / 'archive_inventory.json', inventory)
    with (out / 'verifier_stdout.json').open('w') as stdout, (out / 'verifier_stderr.log').open('w') as stderr:
        proc = subprocess.run([sys.executable, '-B', 'verify_release.py'], cwd=root, env=os.environ.copy(),
                              stdout=stdout, stderr=stderr)
    write_json(out / 'verifier_exit.json', {'exit_status': proc.returncode, 'interpreter': sys.executable, 'cwd': str(root)})
    proc.check_returncode()
    replay = json.loads((out / 'verifier_stdout.json').read_text())
    official_suite = replay['section_1_verification']
    if (replay['status'] != 'PASS' or official_suite['counts'] != {'PASS':161,'LIMITATION':2}
        or official_suite['verification_json_sha256'] != receipt['replay']['section_1_verification']['verification_json_sha256']
        or replay['independent_array_checks'] != receipt['replay']['independent_array_checks']
        or replay['saved_preprocessor_replay'] != receipt['replay']['saved_preprocessor_replay']):
        raise ValueError('Fresh verifier differs from the adjudicated release receipt')
    for split in SPLITS:
        part = replay['saved_preprocessor_replay']['splits'][split]
        if not (part['neural_float32_bitwise_equal'] and part['classical_float32_bitwise_equal']):
            raise ValueError('Preprocessor bitwise replay failed for ' + split)
    return actual
