"""Exhaustive verification of the deployed hard-transition tables, plus tests."""
import json
from collections import deque
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from experiment import ROOT,TRIPLES,INDEX,KEY,B,CONDITIONS,SEEDS
from demo import play
SUM=TRIPLES.sum(1)
N=4096

def certify(table,start=None):
    """Traverse reachable pairs (internal symbol, true carry).
    Recording a shortest path to each pair is sufficient for a counterexample.
    """
    k=table.shape[1]-1
    assert table.shape==(B,k+1,2) and table[:,:,0].max()<10 and table[:,:,1].max()<k
    if start is None: start=k
    queue=deque([(start,0)])
    paths={(start,0):[]}
    nbad=0
    example=None
    while queue:
        s,c=queue.popleft()
        for x,(d,t) in enumerate(table[:,s,:]):
            want=int(SUM[x])+c
            state=(int(t),want//10)
            if int(d)!=want%10:
                nbad+=1
                if example is None:
                    example=paths[s,c]+[x]
            if state not in paths:
                paths[state]=paths[s,c]+[x]
                queue.append(state)
    bad=''
    if example is not None:
        bad=' + '.join(''.join(map(str,row)) for row in TRIPLES[example][::-1].T)
    return dict(certified=int(nbad==0),states=len(paths),transitions=B*len(paths),
                wrong_edges=nbad,counterexample=bad,reachable_symbols=len(set(s for s,c in paths if s!=k)))

def read_codes(table):
    """Calibrate on the units column only. No final answer, no long strings."""
    k=table.shape[1]-1
    symbols=table[:,k,1]
    hist=np.bincount((SUM//10)*k+symbols,minlength=k*3).reshape(3,k)
    return hist,hist.argmax(1)

def as_demo(key,table):
    h,_=read_codes(table)
    return {'model':key,'start':3,'symbols':['A','B','C','START'],
            'meaning':h.argmax(0).tolist(),
            'table':{f'{v:03d}':t.tolist() for v,t in zip(KEY,table)}}

def export_demo(tables):
    order=['pair_101']  # fixed, verified demonstration chosen from this run
    for key in order:
        if key in tables and certify(tables[key])['certified']:
            data=as_demo(key,tables[key])
            assert play(data,['79','68','97'])[0]=='244'
            assert play(data,['79','68','97'],data['meaning'].index(0))[0]=='224'
            (ROOT/'demo.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
            return data
    raise ValueError('No verified 3-symbol machine found')

def examples(n):
    # Independent ordered digits for every column; leading zeros allowed.
    x=INDEX[np.random.default_rng(n+753111).integers(1000,size=(n+1,N))]
    x[-1,:]=0  # one more call on 0+0+0 to read out final carry
    raw=SUM[x].copy()
    for j in range(1,len(x)):
        raw[j]+=raw[j-1]//10
    return x,raw%10,raw//10

def execute(table,x,mode='clean',state=None):
    k=table.shape[1]-1
    s=np.full(x.shape[1],k,dtype=int) if state is None else state.copy()
    y=[]
    trace=[]
    g=np.random.default_rng(42)
    for col in x:
        d,s=table[col,s].T
        y.append(d)
        if mode=='shuffle':
            s=g.permutation(s)
        if mode=='reset':
            s=np.full_like(s,k)
        trace.append(s)
    return np.array(y),np.array(trace)

def inspect(table):
    k=table.shape[1]-1
    h,codes=read_codes(table)
    record=dict(certify(table),n_codes=len(set(codes)),first_purity=h.max(axis=0).sum()/B)
    # Verify a concrete counterexample, including its leading zeros.
    if record['counterexample']:
        a=record['counterexample'].split(' + ')
        b=np.array([list(u[::-1]) for u in a],int)
        x=INDEX[b.T@np.array([100,10,1])][:,None]
        pred=execute(table,np.vstack((x,[[0]])))[0]
        record['incorrect_sum']=int(''.join(map(str,pred[::-1,0])))
        record['true_sum']=sum(map(int,a))
        assert record['incorrect_sum']!=record['true_sum']
    # Force carry j into each of the 220 possible receiver inputs.
    observed=table[:,codes,0].astype(int)
    ideal=(SUM[:,None]+np.arange(3)[None,:])%10
    record['forced_accuracy']=(observed==ideal).mean()
    record['wrong_code_accuracy']=(np.roll(observed,1,axis=1)==ideal).mean()
    a,b=np.where(~np.eye(3,dtype=bool))
    record['effect']=((observed[:,a]-observed[:,b])%10==(a-b)%10).mean()
    for n in (4,20,100):
        x,y,c=examples(n)
        yp,s=execute(table,x)
        record[f'digits{n}']=(yp==y).mean()
        record[f'exact{n}']=(yp==y).all(0).mean()
        if record['certified']:
            assert record[f'exact{n}']==1.
        if n==20:
            for mode in ('reset','shuffle'):
                d,_=execute(table,x,mode)
                record[mode+'_digits']=(d==y).mean()
                record[mode+'_exact']=(d==y).all(0).mean()
            record['carry_accuracy']=(h.argmax(0)[s[:-1]]==c[:-1]).mean()
            # A change in the names of all symbols must not change the answer.
            perm=np.r_[np.roll(np.arange(k),1),k]
            t=table[:,np.argsort(perm),:].copy()
            t[:,:,1]=perm[t[:,:,1]]
            assert np.array_equal(execute(t,x)[0],yp)
            record['relabel_exact']=record['exact20']
    return record,h

def switches(tables):
    # Explore handoff between independent runs, once after position ten.
    # A probe on 000 is evaluated separately, never consumes the input text.
    x,y,c=examples(20)
    rows=[]
    for mode in ('three','pair'):
        for i,j in itertools.permutations(SEEDS,2):
            left=tables[f'{mode}_{i}']
            right=tables[f'{mode}_{j}']
            dx,s=execute(left,x[:10])
            good=(dx==y[:10]).all(0)
            original=s[-1]
            a,b=left[0,:3,0],right[0,:3,0]
            options=list(itertools.permutations(range(3)))
            cost=np.array([np.sum(a!=b[list(perm)]) for perm in options])
            selected=cost.argmin() # deterministic lexicographic tie-break
            scores=[]
            for perm in options:
                state=np.array(perm)[original]
                dy,_=execute(right,x[10:],state=state)
                scores.append((good & (dy==y[10:]).all(0)).mean())
            rows.append(dict(mode=mode,sender=i,receiver=j,identity=scores[0],
                   translated=scores[selected],ties=int((cost==cost.min()).sum()),
                   random=np.mean(scores),permutation='p'+''.join(map(str,options[selected]))))
    return pd.DataFrame(rows)

def summarize(tables):
    rows=[]
    hist=[]
    for mode in CONDITIONS:
        for i in SEEDS:
            row,h=inspect(tables[f'{mode}_{i}'])
            rows.append(dict(seed=i,mode=mode,**row))
            for j,col in enumerate(h.T):
                hist.append(dict(mode=mode,seed=i,symbol='ABCDEF'[j],zero=col[0],one=col[1],two=col[2]))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'results.csv',index=False)
    hist=pd.DataFrame(hist)
    hist.to_csv(ROOT/'dictionary.csv',index=False)
    handoff=switches(tables)
    handoff.to_csv(ROOT/'translation.csv',index=False)
    ss=d.groupby('mode').mean(numeric_only=True).loc[list(CONDITIONS)]
    ss.to_csv(ROOT/'summary.csv')
    print(ss.T.round(4))
    print(handoff.groupby('mode')[['identity','translated','random']].mean().round(4))
    cols=[]
    for a,b,measure in [('three','two','exact20'),('six','three','exact20'),('pair','three','exact20'),
                      ('pair','placebo','exact20'),('pair','three','certified'),('pair','three','exact100')]:
        t=d.pivot(index='seed',columns='mode',values=measure)
        delta=(t[a]-t[b]).values
        lo,hi=np.quantile(np.random.default_rng(821).choice(delta,(10000,len(delta))).mean(1),[.025,.975])
        cols.append(dict(group=a,baseline=b,metric=measure,mean=delta.mean(),low=lo,high=hi,
                         n_win=int((delta>0).sum()),n_draw=int((delta==0).sum())))
    paired=pd.DataFrame(cols)
    paired.to_csv(ROOT/'paired.csv',index=False)
    print(paired.round(4))
    demo=export_demo(tables)
    return d,hist,handoff,paired,demo

if __name__=='__main__':
    summarize(dict(np.load(ROOT/'machines.npz')))
