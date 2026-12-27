"""Reproduce the numeric tests in an isolated tree contained in this directory.

Example: python reproduce.py --suite retired --work check01
Use only 'stage' to check the source tree without network or model calls.
"""
from pathlib import Path
import argparse,sys,hashlib,shutil,subprocess,os
ROOT=Path(__file__).resolve().parent
def check_source():
 for manifest in sorted(ROOT.glob('*.sha256')):
  for row in manifest.read_text().splitlines():
   sha,rel=row.split(maxsplit=1)
   if rel=='corpus/hashes.json':rel='official_hashes.json'
   p=ROOT/rel
   if not p.is_file():raise FileNotFoundError(rel)
   if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError('checksum mismatch '+rel)
 print('Source manifests verified.',flush=True)
def stage(work):
 check_source()
 folder=(ROOT/work).resolve()
 if ROOT not in folder.parents:raise ValueError('work must be a new local subdirectory')
 marker=folder/'.isolated'
 if folder.exists() and not marker.exists():raise FileExistsError(folder)
 out=folder/'indexbridge'
 out.mkdir(parents=True,exist_ok=True)
 marker.touch(exist_ok=True)
 for pattern in ('*.py','*.sha256','*PROTOCOL.md','THIRD_DETAILS.md','GROWTH_ANALYSIS.md','official_hashes.json','external_input.json','archive/*.py','ledger_template.html','ledger_check.js'):
  for source in sorted(ROOT.glob(pattern)):
   target=out/source.relative_to(ROOT)
   target.parent.mkdir(exist_ok=True,parents=True)
   if target.exists():
    if target.read_bytes()!=source.read_bytes():raise ValueError('choose a new working tree for modified code: '+str(source))
   else:shutil.copyfile(source,target)
 (out/'corpus').mkdir(exist_ok=True)
 if not (out/'corpus/hashes.json').exists():shutil.copyfile(out/'official_hashes.json',out/'corpus/hashes.json')
 return out
def execute(suite,work):
 out=stage(work)
 print('Staged at',out,flush=True)
 env=os.environ.copy()
 for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'):env[key]='1'
 env['TOKENIZERS_PARALLELISM']='false'
 def run(cmd):
  print('Running',cmd,flush=True)
  subprocess.run([sys.executable,'-u',*cmd.split()],cwd=out,env=env,check=True)
 if suite=='stage':return
 run('get_stemmer.py')
 for script in ('test_bridge.py','test_zero.py','test_compression.py','test_residual.py','test_growth.py','test_lexical.py','test_append.py'):run(script)
 if suite=='tests':return
 if suite=='external':
  for cmd in ('prepare_inputs.py','external.py scidocs doris','external_audit.py','external_tables.py'):run(cmd)
  return
 full=suite=='full'
 run('prepare_inputs.py 256 64' if full else 'prepare_inputs.py 256')
 run('check_forward.py')
 if full:
  run('test_online.py');run('test_span.py')
  for lim in ('64','256'):
   run('experiment.py '+lim)
   run('neural.py --limit '+lim+' --models era --seeds 444091 444092 444093')
   run('neural.py --limit '+lim+' --models hv --seeds 444091 444092 444093')
   for script in ('summary','audit','coverage_audit','plot','online','joint','audit_online'):run(script+'.py '+lim)
  run('tables.py');run('online_tables.py')
  for script in ('zero_run','zero_summary','zero_audit','zero_table'):run(script+'.py')
 for cmd in ('reserve.py','reserve_encode.py','reserve_score.py','reserve_eval.py','reserve_tables.py',
             'compression_run.py','compression_eval.py','service_audit.py','smoke_service.py','compression_tables.py',
             'absent.py','absent_eval.py','absent_tables.py','speed_compare.py','speed_replay.py','speed_tables.py',
             'ledger_make.py','verify_ledger.py','residual.py','residual_eval.py','residual_tables.py','lexical_service.py','lexical_tables.py','robustness.py','growth.py','growth_eval.py','growth_tables.py','append_score.py','append_eval.py','smoke_append.py','append_tables.py'):run(cmd)
 if full:
  for cmd in ('empty.py','empty_tables.py','trace_encode.py','span_encode.py --modes one random masked','span_score.py','span_compare.py',
              'audit_span.py','trace_score.py','audit_trace.py','span_tables.py'):run(cmd)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--suite',choices=('stage','tests','retired','full','external'),default='stage')
 p.add_argument('--work',default='local_recheck')
 opt=p.parse_args()
 execute(opt.suite,opt.work)
