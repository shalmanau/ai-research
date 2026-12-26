"""Send a reproducible inference-only CPU run. Downloads cover public model, IDs and questions only."""
from pathlib import Path
import sys,hashlib
RECEIPTS=['guard/cache-bank.json','guard/source-bank.json']
SOURCES=['guard/'+p for p in ('data.py','draft.hpp','compilebank.cpp','pack.py','engine.py','online.py','runlive.py')]+['thought/assets.py']
def package(job,tag,n=12,duration=15600,offset=0):
    bundle={n:Path(n).read_text() for n in RECEIPTS+SOURCES}
    bundle.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre='''from pathlib import Path
import os,sys,shutil,tempfile
os.environ.update(TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_DISABLE_TELEMETRY='1')
out=Path.cwd()
here=Path(tempfile.mkdtemp(prefix="by-"))
os.environ['BY_DATA']=str(here/'content')
sys.path.insert(0,str(here))
os.chdir(here)
'''
    pre+='bundle='+repr(bundle)+'\n'
    pre+='''for name,body in bundle.items():
    path=here/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(body)
from guard.runlive import live
try:
    if os.getenv('BY_SMOKE'):
        from guard.certificate import Guard
    else:
'''.replace('from guard.certificate import Guard',"""from guard.online import Session
        print('live entrypoint ready',len(bundle))""")
    pre+=f'        live({tag!r},n={n},time_limit={duration},offset={offset})\n'
    pre+='''finally:
    for p in here.glob("by-hardware-*.json"):
        shutil.copyfile(p,out/p.name)
    os.chdir(out)
'''
    compile(pre,job,'exec')
    dst=Path('runs')/(job+'.py')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():
        raise ValueError('published immutable script')
    dst.write_text(pre);print(job,hashlib.sha256(pre.encode()).hexdigest())
if __name__=='__main__':
    settings={'bylive':('q',12,15600,0),'bycode':('c',12,14900,13)}
    for job in sys.argv[1:]:package(job,*settings[job])
