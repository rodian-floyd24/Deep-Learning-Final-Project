"""Execute unchanged staged notebook in a fresh kernel and record evidence."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,time
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

root=Path(__file__).resolve().parents[1]
p=root/'notebooks/section_1.ipynb'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def source_hash(nb):
    value=[{'cell_type':cell.cell_type,'source':cell.source} for cell in nb.cells]
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
source_paths=sorted((root/'src').glob('*.py'))+sorted((root/'scripts').glob('*.py'))+[root/'config.json',root/'course_alignment.csv',root/'requirements.txt',root/'provenance/manifest.json',root/'provenance/dictionary.json']
source_checksums={str(path.relative_to(root)):sha(path) for path in source_paths}
nb=nbformat.read(p,as_version=4); original_source_hash=source_hash(nb)
started=datetime.now(timezone.utc).isoformat(); timer=time.monotonic()
# NotebookClient starts a new kernel; allow_errors=False is the default and explicit here.
nb=NotebookClient(nb,timeout=1200,kernel_name='python3',allow_errors=False,resources={'metadata':{'path':str(root)}}).execute()
assert source_hash(nb)==original_source_hash
assert source_checksums=={str(path.relative_to(root)):sha(path) for path in source_paths},'Implementation changed during notebook execution'
nbformat.write(nb,p)
body,_=HTMLExporter().from_notebook_node(nb)
(root/'reports/section_1_notebook.html').write_text(body)
code_cells=[cell for cell in nb.cells if cell.cell_type=='code']
assert all(cell.execution_count is not None for cell in code_cells)
assert not any(output.output_type=='error' for cell in code_cells for output in cell.outputs)
record={'status':'PASS','started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-timer,'kernel':'python3; fresh kernel created by NotebookClient','code_cells':len(code_cells),'execution_counts':[cell.execution_count for cell in code_cells],'notebook_source_sha256':original_source_hash,'notebook_sha256':sha(p),'implementation_checksums':source_checksums}
(root/'reports/notebook_execution.json').write_text(json.dumps(record,indent=2))
print(f'Executed {len(code_cells)} code cells successfully; saved notebook, HTML and execution evidence.')
