"""Reproducible driver for immutable evaluation scripts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cortex.pack import package
CORE='source texts stories llama short panel clockwork sinkphase jump timegrid'
def make(job,body,more=''):
    package(['native/'+p+'.py' for p in (CORE+' '+more).split()],"""sys.path.insert(0,str(TEMP/'native'))
import torch as t
import concurrent.futures as cf
t.set_num_threads(2)
t.backends.cuda.matmul.allow_tf32=False
ng=t.cuda.device_count()
print('runtime', t.__version__,ng,flush=True)
def tasks(fn):
    if ng>=2:
        with cf.ThreadPoolExecutor(min(len(fn),ng)) as pool:
            jobs=[pool.submit(k,'cuda:'+str(i%ng)) for i,k in enumerate(fn)]
            for j in jobs:j.result()
    else:
        device='cuda:0' if ng else 'cpu'
        for k in fn:k(device)
def getfiles(tag):
    from source import get
    for f in ('config.json','tokenizer.json','model.safetensors'):get(tag,f)
"""+body,'runs/'+job+'.py')
if __name__=='__main__':
    target=sys.argv[1]
    if target=='nclock':
        make(target,"""from timegrid import dev
from vgrid import dev_v
from texts import data
getfiles('llama')
for k in ('validation','train'):data(k)
tasks([lambda d:dev(OUT/'phase',dev=d),lambda d:dev_v(OUT/'jump',dev=d)])
""",'vgrid')
    elif target=='yfirst':
        make(target,"""from yfirst import run
t.set_num_threads(3)
os.environ['PURGE_TEMP']='1'
run(OUT)
""",'basepins family yfirst')
    elif target=='ytext':
        make(target,"""from ytext import main,REVISIONS
t.set_num_threads(3)
os.environ['PURGE_TEMP']='1'
tags=['lee','2x10','0_1x19_1','1_1x19_0','0_2x9_2','1_2x9_1','2_2x9_0','4x5','1B-Nonloop']
tags+=[k for k in REVISIONS if k not in tags]
main(OUT,tags,n=6)
""",'basepins family yfirst lee ytext')
    elif target=='nfirst':
        make(target,"""from batchgpu import study
study(OUT)
""",'vgrid single sparse counter topcells traverse dilation policies basepins family yfirst lee ytext external items assess batchgpu')
    else:raise KeyError(target)
