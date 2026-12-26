"""Two independent T4 workers. Archive each completed stage to avoid per-file transfer overhead."""
import concurrent.futures as cf
from policies import *
from vgrid import dev_v
from assess import run_tasks
from external import getset
import gc,traceback,shutil

def stage(out,name,dev,callback):
    path=Path('jobs')/name
    path.mkdir(exist_ok=True,parents=True)
    loc=Path(out)/(name+'.zip')
    t0=time.monotonic()
    print('start',dev,name,flush=True)
    try:
        callback(path,dev)
        sync_ok=True
    except Exception as e:
        traceback.print_exc()
        (path/'error.txt').write_text(repr(e))
        sync_ok=False
    shutil.make_archive(str(loc.with_suffix('')),'zip',str(path))
    print('stage',name,dev,round(time.monotonic()-t0,1),'bytes',loc.stat().st_size,sync_ok,flush=True)
    gc.collect()
    if 'cuda' in dev:t.cuda.empty_cache()
    return sync_ok

def study(out,extra_builder=None):
    t.backends.cuda.matmul.allow_tf32=False
    for f in ['config.json','model.safetensors','tokenizer.json']:get('llama',f)
    for key in ['train','validation']:data(key)
    mark=[[],[]]
    def first(dev):
        if 'cuda' in dev:t.cuda.set_device(dev)
        from timegrid import dev as dev_phase
        for nm,fn in [('phase',dev_phase),('circuit',dev_circuit),('policies',dev_policies)]:
            if not stage(out,nm,dev,lambda path,d:fn(path,dev=d)):mark[0].append(nm)
        extra=extra_builder(dev) if extra_builder else None
        if not stage(out,'testwords',dev,lambda path,d:run_tasks(path,'llama',[('lambada',None),('human',None),('mbpp',None)],d,1536,extra=extra)):
            mark[0].append('testwords')
    def second(dev):
        if 'cuda' in dev:t.cuda.set_device(dev)
        for nm,fn in [('jump',dev_v),('dilate',dev_dilate)]:
            if not stage(out,nm,dev,lambda path,d:fn(path,dev=d)):mark[1].append(nm)
        extra=extra_builder(dev) if extra_builder else None
        if not stage(out,'testoptions',dev,lambda path,d:run_tasks(path,'llama',[('easy',None),('arc',None),('hella',1024)],d,1536,extra=extra)):
            mark[1].append('testoptions')
    if t.cuda.device_count()>=2:
        with cf.ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(k,'cuda:'+str(i)) for i,k in enumerate([first,second])]
            for job in jobs:job.result()
    else:
        device='cuda:0' if t.cuda.device_count() else 'cpu'
        first(device);second(device)
    print('failed stages',mark,flush=True)
    if any(mark):raise RuntimeError('One or more stages needs attention')
