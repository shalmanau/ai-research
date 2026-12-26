from guard.package import *
import re
def build(job,device,tags,n,seconds):
    names=SOURCES+RECEIPTS+['guard/'+p+'.py' for p in ('certificate','oracle','tree_engine','tree_policy','run_tree','test_tree_policy','test_tree_engine')]
    bundle={n:Path(n).read_text() for n in names}
    bundle.update({'guard/__init__.py':'','thought/__init__.py':''})
    pre='''from pathlib import Path
import os,sys,shutil,tempfile,gc,time
os.environ.update(TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_DISABLE_TELEMETRY='1')
out=Path.cwd()
here=Path(tempfile.mkdtemp(prefix="cd-"))
os.environ['BY_DATA']=str(here/'content')
sys.path.insert(0,str(here))
os.chdir(here)
'''
    pre+='bundle='+repr(bundle)+'\n'
    pre+=f'device={device!r};tags={tags!r};n={n};seconds={seconds}\n'
    pre+='''for name,body in bundle.items():
    path=here/name;path.parent.mkdir(exist_ok=True,parents=True);path.write_text(body)
    if name.endswith('.py'):compile(body,name,'exec')
from guard.run_tree import live,MODELS,t
from guard.runlive import fetch_model,get_table,data
from guard.test_tree_engine import layout_tests,validate
from guard.test_tree_policy import exercise
MODELS['u']=('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee')
try:
    layout_tests()
    if os.getenv('BY_SMOKE'):
        print('entries',len(bundle),'device',device)
    else:
        started=time.monotonic()
        modeldir=fetch_model('q',data.CACHE)
        exercise(get_table(data.CACHE))
        if device=='cuda':
            validate(modeldir,device,independent=False)
        for tag in tags:
            gc.collect()
            if device=='cuda':t.cuda.empty_cache()
            elapsed=time.monotonic()-started
            if elapsed+240>seconds:break
            live(device,n,int(seconds-elapsed),tag=tag)
            for p in here.glob("cd-hardware-*.json"):
                shutil.copyfile(p,out/p.name)
finally:
    for p in here.glob("cd-hardware-*.json"):
        shutil.copyfile(p,out/p.name)
    os.chdir(out)
'''
    compile(pre,job,'exec')
    dst=Path('runs')/(job+'.py')
    if dst.exists() and dst.read_text()!=pre and (' '+job+' ') in Path('logs/kaggle.txt').read_text():
        raise ValueError('published immutable script')
    dst.write_text(pre);print(job,hashlib.sha256(pre.encode()).hexdigest())
if __name__=='__main__':
    settings={'cctree':('cpu',['q'],12,13700),'ccgpu':('cuda',['q','u'],24,8080)}
    for job in sys.argv[1:]:build(job,*settings[job])
