"""Development only. Calibration from train, query only on WikiText-2 validation."""
from fuse import *
def variants():
    rec=[]
    for src in ('up','down'):
        for lam in (.005,.05,.5,2.0):
            for passing,g in [('independent',0),('chain',0),('chain',128)]:
                rec.append(Recipe(src,passing,lam,g))
    rec.extend(Recipe('up','chain',alpha,1) for alpha in (.005,.05,.5,2.0))
    rec.extend(Recipe('up',p,.5,g) for p in ('partial','delta','shift') for g in (0,128))
    rec.extend(Recipe('joint','chain',a,g,False,v) for a in (.05,.5) for g in (0,128) for v in (.25,1.))
    rec.extend([Recipe('up','chain',.5,g,True) for g in (0,128)])
    return rec
def baseline():
    return [Spec('native'),Spec('delete'),Spec('diagonal',alpha=.0),Spec('bias',alpha=0.),
        *[Spec(m,g,a,h) for m in ['linear','rms','history'] for a in (.05,.5)
            for g,h in [('teacher',0),('student',0),('student',128)]],
        Spec('linear',alpha=.001),Spec('rms','shift'),Spec('rms','partial'),Spec('rms','half'),Spec('rms','delta',.05,128)]
def sweep(dest,tag='raw',device='cuda:0',ns=(8,16,48),test=24):
    if 'cuda' in device:t.cuda.set_device(device)
    m=reader.Decoder(tag,device);skip=mask(m.L)
    for n in ns:
        pre=dest/f'{tag}-{n}'
        if n==16:trial(pre/'point',tag,max(ns),n,[('valid',test)],skip,baseline(),m=m,bs=8)
        lab(pre/'fused',tag,max(ns),n,[('valid',test)],skip,variants(),m=m,bs=8,verify=n==16)
def main(dest):
    import concurrent.futures as cf
    reader.dtype=t.float32
    t.set_num_threads(2)
    print('runtime',t.__version__,t.cuda.device_count(),flush=True)
    t.backends.cuda.matmul.allow_tf32=False
    import runs.ring as rg
    for c in ('train','validation'):rg.get(c)
    jobs=[('raw',(8,16,48)),('sm',(8,16,48))]
    if t.cuda.device_count()>1:
        with cf.ThreadPoolExecutor(2) as pool:
            fut=[pool.submit(sweep,dest,tag,'cuda:'+str(i),ns) for i,(tag,ns) in enumerate(jobs)]
            for f in fut:f.result()
    else:
        for tag,ns in jobs:sweep(dest,tag,'cuda:0' if t.cuda.is_available() else 'cpu',ns)
