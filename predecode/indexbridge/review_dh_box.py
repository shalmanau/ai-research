"""Model-free test of the consensus certificate using q and K[:, I] alone.

No masks, Monte Carlo sampling, solver, external imports, model, vocabulary,
identifiers or text needed. All operations on input probabilities use fractions.
Result of 'inspect' is a witness on r+1 classes, valid on the full vocabulary.
"""
from fractions import Fraction as Q
from pathlib import Path
from statistics import median,mean
import json,sys,gzip


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def solve(B):
    """Solve Bx=1 with exact elimination. Singular matrices return None."""
    n=len(B)
    A=[list(v)+[Q(1)] for v in B]
    for j in range(n):
        pos=next((k for k in range(j,n) if A[k][j]),None)
        if pos is None:return
        A[j],A[pos]=A[pos],A[j]
        A[j]=[z/A[j][j] for z in A[j]]
        for k in range(n):
            if k!=j and A[k][j]:
                A[k]=[x-A[k][j]*y for x,y in zip(A[k],A[j])]
    x=[v[-1] for v in A]
    assert all(dot(x,b)==1 for b in B)
    return x


def inspect(q,K,err=Q(1,10**10)):
    r=len(q)
    q=list(map(Q,q));q=[z/sum(q) for z in q]
    K=[list(map(Q,v)) for v in K]
    assert min(q)>0 and len(K)==r and all(len(v)==r and min(v)>=0 and sum(v)<=1 for v in K)
    rates=[];R=[]
    for i,b in enumerate(K):
        denom=sum(max(0,t-u) for u,t in zip(b,q))
        a=min(q[i],b[i])
        R.append(a)
        rates.append((q[i]-a)/denom if denom else Q(0))
    assert min(rates)>=0 and max(rates)<=1
    for j in range(r):
        R[j]+=sum(z*max(0,b[j]-q[j]) for z,b in zip(rates,K))
    assert sum(R)+sum(z*(1-sum(b)) for z,b in zip(rates,K))==1
    unit=sum(rates)==1 and max(rates)==1
    table=[[a-b for a,b in zip(row,R)] for row in K]
    sol=solve(table)
    margin=Q(0)
    if unit:
        i=rates.index(1)
        assert sol is None and K[i]==R
        margins=[q[i]-K[i][i]]
        for j in range(r):
            if j!=i:margins.extend([K[i][j]-q[j],K[j][j]-q[j]])
        margin=min(margins)
    out=dict(nonsingular=sol is not None,unit=unit,unit_margin=float(margin),
             robust_unit=bool(unit and margin>2*err),score=0.,robust=0.)
    if sol is not None:
        osc=max(sol+[0])-min(sol+[0])
        f=[(max(sol+[0])-v)/osc for v in sol+[0]]
        assert min(f)==0 and max(f)==1
        e=dot(f,R+[1-sum(R)])
        actual=[dot(f,v+[1-sum(v)]) for v in K]
        assert all(e-z==1/osc for z in actual)
        # Compare intended probability rows to stored ones at per-cell err.
        # Acceptance costs err per row. The additional residual mass times a
        # normalized score has error <= (r+2)*err + (2*r)*err per row.
        # Finally, E_K f changes by at most r*err at each vertex.
        loss=(3*r*r+4*r)*err
        out.update(score=float(1/osc),robust=float(max(0,1/osc-loss)),
                   compact=dict(q=list(map(float,q)),K=[list(map(float,x)) for x in K],
                                R=list(map(float,R)),rates=list(map(float,rates)),f=list(map(float,f)),
                                score_R=float(e),score_K=list(map(float,actual))))
    return out


def summarize(rows):
    a=sorted(r['score'] for r in rows)
    b=[r['robust'] for r in rows]
    largest=max(rows,key=lambda a:a['score'])
    return dict(n=len(a),nonsingular=sum(r['nonsingular'] for r in rows),
                unit=sum(r['unit'] for r in rows),robust_unit=sum(r['robust_unit'] for r in rows),
                median=median(a),mean=mean(a),min_positive=min([x for x in a if x>0],default=None),maximum=max(a),
                above_001=sum(x>.01 for x in a),positive_robust=sum(x>0 for x in b),
                above_001_robust=sum(x>.01 for x in b),maximum_detail=largest.get('compact'),
                min_unit_margin=min((r['unit_margin'] for r in rows if r['unit']),default=None))


def run(path):
    data=json.loads(gzip.decompress(Path(path).read_bytes()))
    assert data['complete'] and len(data['runs'])==data['count']
    allrows={}
    for name in ['base','aligned']:
        rows=[inspect(r['q'],r['arms'][name]['K']) for r in data['runs']]
        allrows[name]=summarize(rows)
    print(json.dumps(allrows,indent=2,sort_keys=True,allow_nan=False))
    return allrows


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    # A special singular case, where rates do not sum to one but the hull
    # still contains R. The third, unproposed letter carries the rest.
    rare=inspect([Q('0.5')]*2,[[Q('.3'),Q('.6')],[Q('.3'),Q('.4')]])
    assert not rare['nonsingular'] and not rare['unit']
    path=sys.argv[1] if len(sys.argv)>1 else '../data/dhlocal/dh-medium.json.gz'
    run(path)
