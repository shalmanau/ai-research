"""Bundle related CPU calibration tests in one process group.
On a four-core machine the classifier audit takes three threads and the
two speculative cache replications share the fourth, serially. The
additional decoder audit starts after completion of both. No GPU required.
"""
from pathlib import Path
import sys,subprocess,hashlib,time
def main(out,*jobs):
    root=Path(__file__).resolve().parents[1]
    proc=None;start=time.monotonic()
    def log(*a):print('suite',*a,round(time.monotonic()-start,2),flush=True)
    if 'factor' in jobs:
        path=root/'factcheck/cpu_factor.py'
        assert hashlib.sha256(path.read_bytes()).hexdigest()=='ddfbb348104cf15ddbb154b3a25a1f0151fb986240835e028bd9868dcebb3f31'
        # Avoid mixing the separate runtimes of the two experiments.
        import os
        env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'}
        proc=subprocess.Popen([sys.executable,'-B','-u',str(path)],env=env)
        log('factor started')
    def job(task):
        op,tag,n=task.split('-');nt=1 if op=='db' else 2
        path=str(Path(out)/(op+'-'+tag+'.json.gz'))
        if op=='db':args=['intsafe.after_reject',path,tag,'32',n,'AUTO',str(nt)]
        elif op=='dc':args=['intsafe.dc_exact',path,tag,'224',n,'1','AUTO',str(nt)]
        elif op=='da':args=['intsafe.da_check',path,tag,'32',n,'0','AUTO',str(nt)]
        elif op=='cz':args=['intsafe.decoder',path,tag,'32',n,'1','AUTO',str(nt)]
        else:raise KeyError(op)
        log(task,'starting')
        r=subprocess.run([sys.executable,'-B','-u','-m',*args])
        log(task,'exit',r.returncode)
    for task in jobs:
        if task.startswith('db-'):job(task)
    if proc is not None:log('factor exit',proc.wait())
    for task in jobs:
        if task.startswith(('cz-','da-','dc-')):job(task)
if __name__=='__main__':main(*sys.argv[1:])
