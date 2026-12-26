"""Audit all eight geometric outcomes of the 16-image deployment sweep."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
from energy import write,OUT


def index(a,s):
    L=len(a);i=np.arange(1<<L);source=np.zeros_like(i)
    for j,k in enumerate(a):source|=(((i>>j)&1)^s[k])<<k
    return source


def positions(program,source):
    L=program.shape[1]//2
    a,s=program[:,:L],program[:,L:]
    t=np.arange(1<<L)[None,:];q=np.zeros_like(source)
    for j in range(L):q|=(((t>>j)&1)^s[:,j,None])<<a[:,j,None]
    return np.take_along_axis(source,q,axis=1)


def audit(task,model):
    key='classeszero' if task=='fashion' else 'classes'
    with np.load(OUT/f'{key}-{task}-pixel.npz') as f:
        rows,pi,s,program=[f[k].astype(int) for k in ('rows','permutations','signs','dp')]
        source=np.stack([index(r,h) for r,h in zip(pi,s)])
        base=positions(program,source)
        options={k:positions(f[k].astype(int),source) for k in ('dp','dp-position','dp-directed')}
    b=len(base)
    x=np.arange(1024).reshape(32,32)
    d4=np.stack([np.rot90(a,r).flatten() for a in (x,x[:,::-1]) for r in range(4)])
    def orientation(t):
        result=(t[:,None,:]==d4[None]).all(-1)
        assert np.all(result.sum(-1)==1)
        return result.argmax(-1)
    assigned=np.stack([orientation(base[:,g]) for g in d4],axis=1)
    assert np.all(np.sort(assigned,axis=1)==np.arange(8))
    where=np.argsort(assigned,axis=1)
    choices={k:orientation(v) for k,v in options.items()}
    row=np.arange(b)
    result=[]
    for seed in (173,821):
        with np.load(OUT/f'serve-{task}-pixel-{model}-{seed}.npz') as raw:
            assert np.array_equal(rows,raw['rows'])
            methods=raw['methods'].tolist();p=raw['probabilities'];labels=raw['labels']
            pred=raw['D4answers'][row[:,None],where].argmax(2)
            for k,field in [('dp_info','D4mutual'),('dp_entropy','D4confidence')]:
                choices[k]=assigned[row,raw[field].argmax(1)]
            for k,j in [('original',0),('horizontal',4),('vertical',6)]:
                choices[k]=np.full(len(rows),j)
            clean=p[methods.index('original')].argmax(1)
            assert np.array_equal(pred[:,0],clean)
            for key,sel in choices.items():
                answer=pred[row,sel]
                if key in methods:
                    expected=p[methods.index(key)].argmax(1)
                    assert np.array_equal(answer,expected),(task,seed,key,np.sum(answer!=expected))
                full=(sel==0)
                flipped=sel==4
                same=answer==clean
                result.append(dict(task=task,model=model,seed=seed,groups=b,method=key,
                                  exact_pct=100*full.mean(),horizontal_pct=100*flipped.mean(),
                                  other_pct=100*(~(full|flipped)).mean(),agreement_pct=100*same.mean(),
                                  accuracy_pct=100*(answer==labels).mean(),
                                  same_in_hflip_pct=100*same[flipped].mean() if flipped.any() else '',
                                  **{f'class_{j}':int(np.sum(sel==j)) for j in range(8)}))
    print(task,model,'replayed all orientations for',b,'groups and two seeds',flush=True)
    return result


if __name__=='__main__':
    rows=[]
    for a,b in (('cifar','mse'),('cifar','cnn'),('svhn','mse'),('fashion','mse')):
        rows+=audit(a,b)
    write(rows,'serve_orientation.csv')
