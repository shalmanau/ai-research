from guard.package import *
def build(job,device,tag,n,L,seconds):
    names=SOURCES+RECEIPTS+['guard/'+p for p in ('edit_live.cpp','edit_route.hpp','edit_core.hpp','edit_inputs.py','shifted.py','run_edits.py')]
    bundle={n:Path(n).read_text() for n in names}
    bundle.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre='''from pathlib import Path
import os,sys,shutil,tempfile
os.environ.update(TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_DISABLE_TELEMETRY='1')
out=Path.cwd()
here=Path(tempfile.mkdtemp(prefix="cq-"))
os.environ['BY_DATA']=str(here/'content')
sys.path.insert(0,str(here))
os.chdir(here)
'''
    pre+='bundle='+repr(bundle)+'\n'
    pre+=f'device={device!r};tag={tag!r};n={n};seconds={seconds};L={L}\n'
    pre+='''for name,body in bundle.items():
    path=here/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(body)
from guard.run_edits import live
try:
    if os.getenv("CQ_SMOKE"):print(tag,n,len(bundle))
    else:live(device,tag,n,L,seconds)
finally:
    for p in here.glob("cq-hardware-*.json"):
        shutil.copyfile(p,out/p.name)
    os.chdir(out)
'''
    compile(pre,job,'exec')
    dst=Path('runs')/(job+'.py')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():
        raise ValueError('published immutable script')
    dst.write_text(pre);print(job,hashlib.sha256(pre.encode()).hexdigest())
if __name__=='__main__':
    settings={'cqcpu':('cpu','c',40,192,9550),'cqgpu':('cuda','u',84,256,4470)}
    for job in sys.argv[1:]:build(job,*settings[job])
