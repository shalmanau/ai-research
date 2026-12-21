"""Count correct sums for every ordered triple, without sampling or neural training."""
from itertools import combinations_with_replacement, permutations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
TRIPLES=list(combinations_with_replacement(range(10),3))
WEIGHTS=[len(set(permutations(d))) for d in TRIPLES]
assert sum(WEIGHTS)==1000
# A state is (internal letter, true carry). Use Python integers throughout.
def transitions(t):
    m=np.zeros((10,9),dtype=object)
    for i,digits in enumerate(TRIPLES):
        for s,(digit,nxt) in enumerate(t[i]):
            for carry in range(3 if s!=3 else 1):
                c,d=divmod(sum(digits)+carry,10)
                if d==digit:
                    m[3*s+carry,3*int(nxt)+c]+=WEIGHTS[i]
    end=np.array([int(t[0,s,0]==c) for s in range(3) for c in range(3)],dtype=object)
    return m[9],m[:9],end

def walk(m,steps):
    first,a,end=m
    left=[None,first]
    right=[end]
    for _ in range(1,steps):
        left.append(left[-1]@a)
        right.append(a@right[-1])
    return left,right

def all_lengths(src,dst,key):
    # All sender prefixes of length >= 1, all receiver suffixes of length >= 1.
    first,a,_=src
    _,b,end=dst
    if sum(first)!=1000:
        return False
    def support(v):
        return {i for i,n in enumerate(v) if n}
    def close(states,mat):
        seen=set()
        todo=set(states)
        while todo:
            i=todo.pop()
            if sum(mat[i])!=1000:
                return None
            seen.add(i)
            todo.update(support(mat[i])-seen)
        return seen
    states=close(support(first),a)
    if states is None:
        return False
    received=set()
    for i in states:
        v=b[key[i]]
        if sum(v)!=1000:
            return False
        received.update(support(v))
    after=close(received,b)
    return after is not None and all(end[i] for i in after)

def verify_small(t,u,key):
    # Independent exhaustive enumeration for two columns on one known pair.
    ids=np.repeat(np.arange(len(TRIPLES)),WEIGHTS)
    sums=np.array([sum(TRIPLES[i]) for i in ids])
    d,s=t[ids,3].astype(int).T
    middle,nxt=u[ids[:,None],np.array(key)[s][None,:]].astype(int).transpose(2,0,1)
    actual=d[None,:]+10*middle+100*u[0,nxt,0].astype(int)
    return int(np.sum(actual==sums[None,:]+10*sums[:,None]))

def run():
    tabs=dict(np.load(ROOT/'machines.npz'))
    mats={k:transitions(t) for k,t in tabs.items() if k.startswith(('three_','pair_'))}
    steps={k:walk(m,20) for k,m in mats.items()}
    desc=pd.read_csv(ROOT/'translation.csv')
    rows=[]
    for r in desc.itertuples():
        src=f'{r.mode}_{r.sender}'
        dst=f'{r.mode}_{r.receiver}'
        left=steps[src][0]
        right=steps[dst][1]
        for method,code in [('identity','012'),('translated',r.permutation[1:])]:
            perm=list(map(int,code))
            assert sorted(perm)==[0,1,2]
            key=[3*x+c for x in perm for c in range(3)]
            proved=all_lengths(mats[src],mats[dst],key)
            if r.sender==101 and r.receiver==103:
                assert verify_small(tabs[src],tabs[dst],perm)==left[1]@right[1][key]
            for cut in range(1,20):
                count=left[cut]@right[20-cut][key]
                assert type(count) is int and 0<=count<=10**60
                if proved:
                    assert count==10**60 and getattr(r,method)==1
                rows.append(dict(mode=r.mode,sender=r.sender,receiver=r.receiver,
                                 method=method,cut=cut,successes=count,
                                 fraction=count/10**60,certified=int(proved)))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'exact.csv',index=False)
    return df

if __name__=='__main__':
    df=run()
    print(df.query('cut==10').groupby(['mode','method']).agg({'fraction':'mean','certified':'sum'}))
