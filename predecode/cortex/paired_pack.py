"""One private job with stage-level archives. No weights or local calibration examples are uploaded."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
from cortex.pack import files,package
from native.jobs import CORE
def pack(dest,recover=False):
    names=files+['cortex/'+k+'.py' for k in ('paired_gpu','invariants','stabilize','propagate','recover')]
    names+=['folding/'+k+'.py' for k in ('calibration_trace','regress','methods','dual','fuse','dev')]
    names+=['native/'+k+'.py' for k in (CORE+' single sparse counter codebook messages').split()]
    code="""sys.path[:0]=[str(TEMP/'folding'),str(TEMP/'native')]
import torch as t
import concurrent.futures as cf
import traceback,time,gc,shutil
import paired_gpu
import messages
import dev
from source import get
from texts import data
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32=False
ng=t.cuda.device_count()
print('runtime', t.__version__,ng,flush=True)
def stage(name,fn):
    d=TEMP/'jobs'/name;d.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    try:fn(d)
    except Exception as e:
        traceback.print_exc()
        (d/'error.txt').write_text(repr(e))
    shutil.make_archive(str(OUT/name),'zip',str(d))
    gc.collect()
    if ng:t.cuda.empty_cache()
    print('done',name,round(time.monotonic()-t0,1),flush=True)
def intervene():
    for key in ('config.json','model.safetensors','tokenizer.json'):get('llama',key)
    for k in ('validation','test','news'):data(k)
    def first(device):
        stage('codes-dev',lambda p:messages.run(p,device,'validation',6,128,0))
    def second(device):
        for split in ('test','news'):
            stage('codes-'+split,lambda p:messages.run(p,device,split,8,128,65536))
    if ng>=2:
        with cf.ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(k,'cuda:'+str(i)) for i,k in enumerate([first,second])]
            for job in jobs:job.result()
    else:
        device='cuda:0' if ng else 'cpu'
        first(device);second(device)
if os.getenv('CHECK_ASSEMBLY'):
    print('imports passed')
    raise SystemExit(0)
stage('paired',paired_gpu.run)
try:intervene()
except Exception as e:
    traceback.print_exc()
    (OUT/'codebook-error.txt').write_text(repr(e))
stage('folded',dev.main)
"""
    if recover:
        names=names+['runs/expand.py']
        code=code.replace("if os.getenv('CHECK_ASSEMBLY'):", """from runs import expand as extra
def q15qa(dest):
    d='cuda:0' if t.cuda.is_available() else 'cpu'
    extra.out=dest
    extra.dtype=t.float32
    if d!='cpu':t.cuda.set_device(d)
    m=extra.Decoder('q15',d)
    assert m.E.dtype==t.float32
    print('recovery',m.tag,m.E.dtype,m.sha,flush=True)
    extra.measure(m,'dev',600,budget=1800)
    extra.measure(m,'learn',3072,budget=1800,modes=())
if os.getenv('CHECK_ASSEMBLY'):""").replace("stage('paired',paired_gpu.run)","stage('paired',paired_gpu.run)\nstage('q15qa',q15qa)")
    package(names,code,'runs/'+dest+'.py')
if __name__=='__main__':pack(sys.argv[1],'recover' in sys.argv)
