"""Private 2×T4 experiment. Save each exact checkpoint and its evaluation before the next start."""
from eval_depth import *
from corpora import prepare
from concurrent.futures import ThreadPoolExecutor
ARMS=[('free',None),('clock',None),('scale',None),('step',None),('fixed',6),('rest',None),('fixed',4),('fixed',8),('vector',None),('prefix',None)]
SEEDS=[21713,5711,8849]
def run(out,lex,smoke=False):
    out=Path(out)
    gpus=t.cuda.device_count()
    if not smoke:assert gpus>=1
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    cfg=Config() if not smoke else Config(width=64,heads=2,ff=128,T=32)
    steps=2048 if not smoke else 8
    batch=64 if not smoke else 4
    total=steps*batch*cfg.T
    arrays=prepare(total+1,1048576 if not smoke else 20000,lex=lex,save=out)
    programs=[(mode,fixed,seed) for seed in (SEEDS if not smoke else SEEDS[:1]) for mode,fixed in ARMS]
    if smoke:programs=programs[:2]
    print('run',gpus,programs,total,flush=True)
    t0=time.perf_counter()
    def worker(device,todo):
        if 'cuda' in device:t.cuda.set_device(device)
        for mode,fixed,seed in todo:
            d=out
            m,name=train(arrays[0],arrays[1],d,mode,seed=seed,device=device,steps=steps,batch=batch,cfg=cfg,fixed=fixed,watch=256)
            evaluate(m,d,name,mode,arrays[1],dev=device,batch=32 if not smoke else 4,neval=512 if not smoke else 8,fixed=fixed)
            del m
            if 'cuda' in device:t.cuda.empty_cache()
            print('complete',name,round(time.perf_counter()-t0,1),flush=True)
    if gpus>=2:
        # Alternate arm assignment to limit time imbalance from the 4- and 8-step controls.
        gpua=[];gpub=[]
        for i,(mode,fixed,seed) in enumerate(programs):
            if (i+i//10)%2:gpua.append((mode,fixed,seed))
            else:gpub.append((mode,fixed,seed))
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(worker,'cuda:'+str(i),v) for i,v in enumerate([gpua,gpub])]
            for job in jobs:job.result()
    else:worker('cuda:0' if gpus else 'cpu',programs)
if __name__=='__main__':
    run('reports/budget/package-smoke','budget/stories4096.json',smoke=True)
