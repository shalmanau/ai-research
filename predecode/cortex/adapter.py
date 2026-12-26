"""Estimate a numerical interface from two unpaired calibration matrices. No test tokens."""
from match import *
from frames import *
from readjust import refine
import json,hashlib
def build(x,y,d,seed,name='coarse',kind='frame',steps=12,full=False):
    a=preproc(x);b=preproc(y)
    if kind=='perm':
        assert d==1
        p=np.random.default_rng(seed).permutation(a.shape[1])
        q=np.ones((len(p),1,1),'f');sols={}
        # Only the two channel correlation summaries are passed to the aligner.
        K=corr(a);H=corr(b[:,p])
        for method in (['coarse','raw','mid','fine'] if full else [name]):
            sols[method]=(mapping(next(algo(K,H,method,20))[1]),q.copy())
        return p,q,sols
    A,B,source,target,p,q=make_pair(a,b,d,seed)
    sols={}
    for method,pi,U in hidden_frames(A,B,source,target,steps=steps,controls=full,mode=name):
        sols[method]=(pi,U)
    if d>1:
        sols['refine']=refine(A,B,source,target,*sols['polar'],steps=steps)
    if full:
        pi=np.argsort(p);tb=(None,)+tuple(z[pi] for z in target[1:])
        sols['oracle_pca']=(pi,pcsync(A,permute(B,pi),source,tb))
        if not np.array_equal(pi,sols['polar'][0]):
            val,_,_=relay(A,permute(B,pi),steps=steps)
            sols['oracle_polar']=(pi,project(val,source,tb))
        else:sols['oracle_polar']=sols['polar']
    return p,q,sols
def rows(p,q,sols):
    for method,(pi,U) in sols.items():
        yield dict(method=method,**metrics(pi,U,p,q))
def save(p,q,sols,base):
    # The hidden intervention is held apart from the candidate solutions.
    np.savez(base+'-change.npz',p=p,q=q)
    np.savez(base+'-maps.npz',**{method+'-'+key:v for method,(pi,U) in sols.items() for key,v in zip(('map','basis'),(pi,U))})
def loadmap(base):
    h=np.load(base+'-change.npz')
    r=np.load(base+'-maps.npz')
    return h['p'],h['q'],{key[:-4]:(r[key],r[key[:-4]+'-basis']) for key in r if key.endswith('-map')}
def tagof(model,src,lang,k,seed,d,kind):
    return f'{model}_{src}_{lang}_{k}_{seed}_{d}_{kind}'
def run(model,lang,k,n,seed,d=4,kind='frame',src='wiki',other=None,dest='reports/links',full=True):
    t0=time.monotonic()
    x=get(other or model,src,k)
    if lang=='split':
        assert len(x)>=2*n
        y=x[-n:];x=x[:n]
    else:x=x[:n];y=get(model,lang,k,n)
    assert len(x)==len(y)==n
    tag=tagof(model,src,lang,k,seed,d,kind)
    if other:tag+='-from-'+other
    Path(dest).mkdir(exist_ok=True,parents=True)
    label=str(Path(dest)/tag)
    print(tag,x.shape,y.shape,flush=True)
    p,q,sols=build(x,y,d,seed,kind=kind,full=full)
    save(p,q,sols,label)
    rec=list(rows(p,q,sols))
    with open(label+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rec[0]);writer.writeheader();writer.writerows(rec)
    for r in rec:print(tag,r,flush=True)
    print('elapsed',time.monotonic()-t0,flush=True)
    return label
def main():
    model,lang,k,n=sys.argv[1:5]
    for d,kind,seed in [(4,'frame',713424),(1,'perm',618731),(1,'frame',334991)]:
        run(model,lang,int(k),int(n),seed,d,kind,full=True)
if __name__=='__main__':main()
