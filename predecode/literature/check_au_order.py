"""Detect ordinal contradictions for arbitrary additive F/R effects using only top-1 bits.
An observed y win means row>column. A teacher win (when teacher wrong) gives reverse.
"""
from pathlib import Path
import csv
import itertools
from collections import Counter
import re
import sys
import numpy as np


def witness(x,detail=False):
    """x[R,C,N] in {-1,0,1}. 0 denotes an unknown pairwise preference."""
    nr,nc,n=x.shape
    # Compress any row_i -> column_j -> row_k path into a single row arc.
    g=(x[:,None,:,:]<0)&(x[None,:,:,:]>0)
    adj=g.any(2)
    reach=adj.copy()
    for i in range(nr):
        reach|=reach[:,i:i+1]&reach[i:i+1,:]
    impossible=reach[np.arange(nr),np.arange(nr)].any(0)
    direct=(adj&adj.transpose(1,0,2)).any((0,1))
    assert not (direct & ~impossible).any()
    if not detail:
        return impossible,direct
    out=[]
    for a in np.flatnonzero(impossible):
        mat=adj[:,:,a]
        teams=np.intersect1d(np.where(mat.any(0))[0],np.where(mat.any(1))[0])
        from collections import deque
        q=deque((int(i),) for i in teams)
        record=None
        while q:
            path=q.popleft()
            if mat[path[-1],path[0]]:
                record=path
                break
            for i in np.flatnonzero(mat[path[-1]]):
                if i not in path:
                    q.append(path+(int(i),))
        assert record and (direct[a]==(len(record)==2))
        arcs=[]
        for i,k in zip(record,record[1:]+record[:1]):
            j=int(np.flatnonzero(g[i,k,:,a])[0])
            assert x[i,j,a]==-1 and x[k,j,a]==1
            arcs.append((i,j,k))
        out.append((int(a),arcs))
    return impossible,direct,out


def verify():
    # Exhaust 3x3 with unknown entries. Alternate independent test tries every row order.
    arr=np.array(list(itertools.product([-1,0,1],repeat=9)),dtype='b').T.reshape(3,3,-1)
    bad,plain=witness(arr)
    feasible=np.zeros(arr.shape[-1],bool)
    for order in itertools.permutations(range(3)):
        ordered=arr[list(order)]
        ok=np.ones_like(feasible)
        for i,j in itertools.combinations(range(3),2):
            ok&=~((ordered[i]>0)&(ordered[j]<0)).any(0)
        feasible|=ok
    assert (bad==~feasible).all()
    complete=(arr!=0).all((0,1))
    assert (bad[complete]==plain[complete]).all()
    print('exhaustive',len(bad),'contradictions',bad.sum(),'require long cycle',(bad&~plain).sum())


def grid(tags,repertory):
    fields={}
    for i,key in enumerate(tags):
        if not key.startswith('F'):
            continue
        f,r,d,b=re.fullmatch(r'F(..)R(..)D(.)B(-?\d+)',key).groups()
        if repertory=='core' and not (b=='0' and d=='0' and f[0]==f[1] and r[0]==r[1]):
            continue
        if repertory=='kv' and not (b=='0' and d=='0'):
            continue
        row=f+'B'+b
        col=r+'D'+d
        assert (row,col) not in fields
        fields[row,col]=i
    return fields


def run(folder):
    examples=[]
    for corpus in ['book','test','news']:
        with np.load(folder/(corpus+'.npz'),allow_pickle=False) as rec:
            tags=rec['methods'].tolist()
            scores=rec['stats'].astype('d')
        assert len(set(tags))==29 and tags[0]=='full'
        assert (scores[0,:,:,0]==1).all() and np.isin(scores[...,:2],[0.,1.]).all()
        teacher=scores[0,:,:,1].astype(bool)
        # When teacher wins, the two bits coincide and every cell is unknown.
        signs=(scores[...,1]-scores[...,0]).astype('b')
        assert (signs[:,teacher]==0).all()
        prev=np.zeros(teacher.size,bool)
        for repertory in ['core','kv','all']:
            fields=grid(tags,repertory)
            rows=sorted({x for x,y in fields})
            cols=sorted({y for x,y in fields})
            x=np.zeros((len(rows),len(cols),teacher.size),dtype='b')
            for (row,col),i in fields.items():
                x[rows.index(row),cols.index(col)]=signs[i].ravel()
            bad,short,paths=witness(x,True)
            assert not (prev&~bad).any()
            base=None
            if repertory=='core':
                primary=x[[0,2,0,2],[0,0,2,2]]
                base=abs(primary[0]-primary[1]-primary[2]+primary[3])==4
                assert not (base&~short).any()
                print(corpus,'teacher wrong',int((~teacher).sum()),'total',teacher.size,'primary XOR',int(base.sum()))
            print(corpus,repertory,len(rows),len(cols),len(fields),'short',short.sum(),
                  'any',bad.sum(),'new',(bad&~prev).sum(),'documents',bad.reshape(teacher.shape).any(1).sum())
            for a,arcs in paths:
                doc,pos=np.unravel_index(a,teacher.shape)
                items=[]
                for i,j,k in arcs:
                    items.extend([tags[fields[rows[i],cols[j]]],tags[fields[rows[k],cols[j]]]])
                examples.append(dict(corpus=corpus,repertory=repertory,doc=doc,position=int(pos)+32,
                    length=2*len(arcs),steps=' '.join(items)))
            prev=bad
    if examples:
        with (Path(__file__).parent/'au-order.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=examples[0].keys())
            writer.writeheader()
            writer.writerows(examples)


if __name__=='__main__':
    verify()
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data/lockone')
