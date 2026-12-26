"""One log density ratio per possible single edit. Local caches contain no text."""
from cases import *
from transfer.ppm27 import scores as ppm
def pth(method,ds,clean=False):
    return cache/(method+'-'+ds+('-clean' if clean else '')+'.npy')
def pack(pred,ds,clean=False):
    return np.concatenate([a.ravel() for z in pred for a in z])
def store(pred,method,ds,clean=False):
    a=pack(pred,ds,clean)
    assert a.dtype==np.float32 and np.isfinite(a).all()
    np.save(pth(method,ds,clean),a)
def read(method,ds,clean=False):
    a=np.load(pth(method,ds,clean),mmap_mode='r')
    i=0;z=[]
    for row in cases(ds):
        n=len(row.reference if clean else row.source)
        j=i+(n+1)*28;k=j+n*28;l=k+n-1
        z.append((a[i:j].reshape(-1,28),a[j:k].reshape(-1,28),a[k:l]))
        i=l
    assert len(a)==i
    return z
def process(method,sets,clean=False,opt=None):
    todo=[ds for ds in sets if not pth(method,ds,clean).exists()]
    if not todo:return
    t0=time.monotonic();n=0
    texts=[r.reference if clean else r.source for ds in todo for r in cases(ds)]
    print('start',method,todo,len(texts),sum(map(len,texts)),clean,flush=True)
    if method.startswith('ppm'):
        s=ppm(texts,executable='transfer/cache/ppm27',order=int(method[3]),reverse=method.endswith('r'),pad=True,limit=int(opt or 0))
    else:
        from predict import scores,loadmodel
        s=scores(loadmodel(opt),texts)
    for ds in todo:
        n2=n+len(cases(ds))
        store(s[n:n2],method,ds,clean)
        n=n2
    print('finish',method,time.monotonic()-t0,flush=True)
if __name__=='__main__':
    import sys
    for m in sys.argv[1].split(','):process(m,sys.argv[2].split(','),bool(int(sys.argv[3])),sys.argv[4] if len(sys.argv)>4 else None)
