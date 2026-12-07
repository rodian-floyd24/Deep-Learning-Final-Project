"""Run the complete discovered software suite and save real structured results."""
from pathlib import Path
from datetime import datetime,timezone
import io,json,sys,time,unittest,hashlib
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
stream=io.StringIO();started=datetime.now(timezone.utc).isoformat();timer=time.monotonic()
source_paths=sorted((root/'src').glob('*.py'))+sorted((root/'tests').glob('*.py'))+[root/'config.json',Path(__file__).resolve()]
before={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
suite=unittest.defaultTestLoader.discover(str(root/'tests'))
result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
(root/'reports/test_results.txt').write_text(f'Executed UTC: {started}\nSynthetic fixtures verify software only; empirical findings use actual NFIP data.\n\n'+stream.getvalue())
after={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
assert before==after,'Source or tests changed during test execution; rerun unchanged files'
summary={'source_checksums':before,'status':'PASS' if result.wasSuccessful() else 'FAIL','started_utc':started,'elapsed_seconds':time.monotonic()-timer,'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'failure_details':[{'test':str(test),'traceback':trace} for test,trace in result.failures+result.errors]}
(root/'reports/test_results.json').write_text(json.dumps(summary,indent=2))
print(stream.getvalue());print(json.dumps(summary,indent=2))
raise SystemExit(0 if result.wasSuccessful() else 1)
