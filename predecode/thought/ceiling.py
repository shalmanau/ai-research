"""Noncausal bounds. Price the provisional answer when required.
Within a domain each additional correct response is worth 1, so sorted extra costs
give the integer optimum. No policy receives any of these fields as a feature.
"""
from pathlib import Path
import numpy as np
from itertools import product
from thought import score as S
import argparse

def frontier(hit,price):
    assert np.shape(hit)==np.shape(price) and np.isin(hit,[0,1]).all()
    assert np.isfinite(price).all() and (price>=0).all()
    first=price.min(1)
    first_hits=(hit*(price==first[:,None])).max(1)
    needed=np.min(np.where(hit,price,np.inf),axis=1)-first
    upgrades=np.sort(needed[(first_hits==0)&np.isfinite(needed)])
    return int(first_hits.sum()),first.sum()+np.r_[0.,np.cumsum(upgrades)]
def best_at(front,budget):
    base,cost=front
    i=np.searchsorted(cost,budget+1.e-10,side='right')-1
    return None if i<0 else base+int(i)
def price_at(front,target):
    base,cost=front
    i=max(int(target)-base,0)
    return float(cost[i]) if i<len(cost) else None

def analyze(rows,dest):
    assert {q['split'] for q in rows}=={'train'}
    answers=[];hops=[]
    for group in sorted({q['domain'] for q in rows}):
        rr=[q for q in rows if q['domain']==group];n=len(rr)
        acc=lambda k:np.array([q['trace'][str(k)]['hit'] for q in rr])
        cost=lambda k,method:np.array([S.bill(q,k,method) for q in rr])
        baseline=cost(120,None).sum();late=cost(192,None).sum()
        for bits in product([0,1],repeat=3):
            use=np.stack([acc(c)==b for c,b in zip((48,120,192),bits)]).all(0)
            hops.append(dict(domain=group,hits='h'+''.join(map(str,bits)),n=int(use.sum()),total=n))
        for mode in [None,'native','shift','challenge']:
            for caps in [(48,192),(48,120,192)]:
                # The 120 answer is charged only if selected, an optimistic multi-exit bound.
                h=np.stack([acc(c) for c in caps],1)
                p=np.stack([cost(c,mode) for c in caps],1)
                front=frontier(h,p)
                limits=[]
                for b in (baseline,.75*late,late):
                    ans=best_at(front,b)
                    limits.append('infeasible' if ans is None else 100*ans/n)
                price192=price_at(front,int(h[:,-1].sum()))
                target=int(h[:,-1].sum())+int(np.ceil(n*.05))
                price5=price_at(front,target)
                z=dict(domain=group,n=n,mode=mode or 'preknown',choices='-'.join(map(str,caps)),
                    correct_at_48=int(h[:,0].sum()),correct_at_192=int(h[:,-1].sum()),total_possible=int(h.max(1).sum()),
                    max_at_price120=limits[0],max_at_75pct192=limits[1],max_at_price192=limits[2],
                    min_relative_to_match192=price192/late,
                    min_relative_to_beat192by5='impossible' if price5 is None else price5/late)
                answers.append(z)
                if mode=='shift' and len(caps)==2:print(z)
    S.table(str(dest)+'-ceiling.csv',answers);S.table(str(dest)+'-histories.csv',hops)

def selftest(n=60):
    rng=np.random.default_rng(81499)
    idx=np.arange(5)
    for i in range(n):
        h=rng.integers(2,size=(5,3))
        p=rng.integers(0,8,size=(5,3))
        selected=np.asarray(list(product(range(3),repeat=5)))
        values=h[idx,selected].sum(1)
        costs=p[idx,selected].sum(1)
        front=frontier(h,p)
        for k in range(36):
            z=values[costs<=k]
            assert best_at(front,k)==(int(z.max()) if len(z) else None)
        for target in range(7):
            z=costs[values>=target]
            assert price_at(front,target)==(int(z.min()) if len(z) else None)
    print(n,'fixtures',n*len(selected),'programs enumerated, frontier verified')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('paths',nargs='*')
    a.add_argument('--dest',default='results/bt-pilot')
    cfg=a.parse_args()
    if not cfg.paths:selftest()
    else:analyze(S.read(cfg.paths),cfg.dest)
