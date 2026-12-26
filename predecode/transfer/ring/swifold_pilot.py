"""Small matched check against the parent's CPU cache. No model selection or held-out claims."""
import os,sys,time,json,csv,resource
from pathlib import Path
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'native'))
import torch as t
import numpy as np
from vocabulary import SparseLlama
from swifold import observed_step,fit,apply,prefix,tail,error,static_matrix,write
from panel import matrix
from texts import tokens
OUT=Path('results/ring')
def read(key):
    path=ROOT/'cache'/'native'/f'path-llama-{key}-2-128-10-0.npy'
    return list(t.from_numpy(np.load(path))[:11])
def tape(m,z,i):
    h,q=observed_step(m,z[i-1])
    e=error(h,z[i]);print('cache replay',i,e,flush=True)
    assert e<.001
    return z[:i+1],{i:q}
def run():
    start=time.monotonic();m=SparseLlama('cpu')
    train=read('train')
    val=[a[:1,:48].contiguous() for a in read('validation')]
    here=Path.cwd()
    try:
        os.chdir(ROOT)
        u=t.tensor(tokens(m,'validation',1,48))
    finally:os.chdir(here)
    assert t.equal(val[0],m.embed(u))
    outputs=dict(teacher=m.exit(val[10]))
    diagnostics=[]
    for k in (8,5):
        i=k-2;r=10-k
        a=tape(m,train,i);b=tape(m,val,i)
        anchor=val[i][:,0]
        for j in range(r):anchor=m.single(anchor)
        print('anchor',i,error(anchor,val[8][:,0]),flush=True)
        outputs[f'{k}-native']=m.exit(val[k])
        for method in ('state','ridge','g05','dual','branch'):
            rule=fit(m,a,train[8],k,i,method,'bridge')
            y=apply(m,prefix(b,i),rule,anchor)
            alt=static_matrix(m,rule)
            if alt:
                h,_=observed_step(m,val[i-1],alt)
                h[:,0]=anchor
                d=error(tail(m,h,2),y);assert d<.002
                diagnostics.append(dict(k=k,method=method,relative=d))
            outputs[f'{k}-{method}']=m.exit(y)
        print('loaded',k,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,'elapsed',time.monotonic()-start,flush=True)
    scores=matrix(m,outputs['teacher'],outputs,u)
    rows=[]
    for key,v in scores.items():
        a,b,c,g=v[:,4:].astype(float).mean((0,1))
        rows.append(dict(method=key,accuracy=100*b,agree=100*a,nll=c,kl=g))
        print(key,round(100*b,2),round(c,4),round(g,4),flush=True)
    print('elapsed',time.monotonic()-start,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
    write(rows,OUT/'swifold_pilot.csv');write(diagnostics,OUT/'swifold_pilot_check.csv')
    np.savez_compressed(OUT/'swifold_pilot.npz',**scores)
if __name__=='__main__':run()
