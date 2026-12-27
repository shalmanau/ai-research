"""Independent joint-law LP and network audit for the blind E3 task.

No imports from the lead implementation. The full LP variable set is one
weight per binary string. The candidate network uses only the proposed list.
"""
from pathlib import Path
from itertools import product
from math import comb
from scipy.optimize import linprog
import numpy as np
import csv, json, os, sys, time, warnings
from scipy.optimize import OptimizeWarning
from scipy.sparse import csr_matrix
warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
DST=Path(__file__).parent
SEED=12272026


def queries(h):
    return [(1,i,i) for i in range(h)]+[(b,i,j) for i in range(h) for j in range(i+1,h)
                                    for b in ([1] if j==i+1 else [0,1])]


def retain(h,k,key):
    b,i,j=key;l=j+1-i
    if l==1 or (b==1 and l in [k,k+1]):return True
    central_zero=(b==0 or l==2) and k-1<=i and j<=h-k
    central_one=(b==1 and l<k and k<=i and j<=h-k-1)
    return h>2*k and (central_zero or central_one)


def patterns(h):
    return np.array(list(product([0,1],repeat=h)),dtype=np.int8)


def features(X,keys):
    return np.array([(X[:,i:j+1]==b).all(1) for b,i,j in keys],dtype=np.int8)


def target(X,k):
    return np.column_stack([X[:,i:i+k].all(1) for i in range(0,X.shape[1]-k+1)]).any(1).astype(float)


def lp(A,t,y):
    # Safe presolve only. Constant observations prohibit every violating atom.
    keep=np.ones(A.shape[1],bool)
    fixed=(t==0)|(t==1)
    if fixed.any():keep=(A[fixed]==t[fixed,None]).all(0)
    assert keep.any()
    mat=np.vstack([np.ones(keep.sum()),A[~fixed,:][:,keep]])
    ref=np.r_[1.,t[~fixed]]
    test=y[keep]
    if test.min()==test.max():return np.repeat(test[0],2)
    result=[]
    for sign in [1,-1]:
        ans=linprog(sign*test,A_eq=mat,b_eq=ref,bounds=(0,None),method='highs',
              options={'threads':1,'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
        assert ans.success,(ans.message,t)
        assert np.max(np.abs(mat@ans.x-ref))<1.e-7
        result.append(ans.fun*sign)
    return np.asarray(result)


def flow(edges,source,sink):
    """Float-capacity augmenting paths for the independent network check."""
    graph={}
    for i,j,c in edges:
        assert c>=-1.e-9,(i,j,c)
        graph.setdefault(i,{})[j]=graph.setdefault(i,{}).get(j,0)+max(0.,c)
        graph.setdefault(j,{}).setdefault(i,0.)
    total=0.
    while True:
        pred={source:None};queue=[source]
        for x in queue:
            if x==sink:break
            for z,c in graph.get(x,{}).items():
                if c>1.e-13 and z not in pred:pred[z]=x;queue.append(z)
        if sink not in pred:return total
        p=sink;amount=np.inf
        while p!=source:
            x=pred[p];amount=min(amount,graph[x][p]);p=x
        p=sink
        while p!=source:
            x=pred[p];graph[x][p]-=amount;graph[p][x]+=amount;p=x
        total+=amount


def network(h,k,moment):
    """The dictionary must contain only the reduced moment list."""
    def q(b,i,j):
        if i<0 or j>=h:return 0.
        assert i<=j
        if b==0 and i==j:return 1.-moment[1,i,i]
        if b==0 and i+1==j:
            return 1.-moment[1,i,i]-moment[1,j,j]+moment[1,i,j]
        assert retain(h,k,(b,i,j)), (h,k,b,i,j)
        return moment[b,i,j]
    end=h-k
    start={i:q(1,i,i+k-1)-q(1,i-1,i+k-1) for i in range(end+1)}
    finish={i:q(1,i-k,i-1)-q(1,i-k,i) for i in range(k,h+1)}
    total=sum(start.values())
    assert abs(total-sum(finish.values()))<1e-10
    if end<=k:return np.repeat(total,2)
    def mass(b,i,s):
        return q(b,i,s-1)-q(b,i-1,s-1)-q(b,i,s)+q(b,i-1,s)
    def load(b,i):
        return q(b,i,i)-q(b,i-1,i)
    common=[];bridge=[];escape=[]
    src='beg';dst='end'
    for i in range(k,end):
        common.append((src,(0,i),finish[i]))
        z=load(0,i)
        for s in range(i+1,end+1):
            c=mass(0,i,s)
            common.append(((0,i),(1,s),c));z-=c
        escape.append(((0,i),dst,z))
    for i in range(k+1,end+1):
        bridge.append(((1,i),dst,start[i]))
        z=load(1,i)-start[i]
        for s in range(i+1,min(end,i+k)):
            c=mass(1,i,s)
            common.append(((1,i),(0,s),c));z-=c
        escape.append(((1,i),dst,z))
    escape.append((src,dst,sum(finish[i] for i in range(end,h+1))))
    return np.asarray([total-flow(common+bridge,src,dst),flow(common+escape,src,dst)])


def witnesses(h,k,key):
    b,i,j=key;l=j+1-i
    assert retain(h,k,key) and l>=2
    def pad(s,start):return '0'*start+s+'0'*(h-start-len(s))
    def swap(fn):
        return [fn(0,0),fn(1,1)],[fn(0,1),fn(1,0)]
    if b==1 and l in (k,k+1):
        if k==2 and l==2:
            def make(a,c):
                return ''.join(str({i-1:1-a,i:a,i+1:c,i+2:1-c}.get(t,0)) for t in range(h))
            return 'marked_pair',*swap(make)
        return 'marked',*swap(lambda a,c:pad(str(a)+'1'*(l-2)+str(c),i))
    if l==2:
        reverse=(h-j-1<k)
        side=h-j-1 if reverse else i
        assert side>=k-1 and h-side-2>=k
        def rep(s):
            u,x,y,v=s
            w=pad(u*(k-1)+x+y+v*k,side-k+1)
            return w[::-1] if reverse else w
        return 'bridge_pair'+('_reverse' if reverse else ''),[rep(s) for s in ['0100','1010','1101']], [rep(s) for s in ['0110','1001','1100']]
    if b==0:
        return 'zero',*swap(lambda a,c:pad('1'*(k-1)+str(a)+'0'*(l-2)+str(c)+'1'*(k-1),i-k+1))
    return 'short_one',*swap(lambda a,c:pad(str(1-a)*k+str(a)+'1'*(l-2)+str(c)+str(1-c)*k,i-k))


def witness_check(h,k,key,A,F,keys,do_lp):
    kind,g,r=witnesses(h,k,key)
    assert len({len(s) for s in g+r})==1 and len(g[0])==h
    assert len(g)==len(r)
    cols=[[int(s,2) for s in p] for p in (g,r)]
    counts=[A[:,c].sum(1) for c in cols]
    diff=counts[1]-counts[0]
    assert np.flatnonzero(diff).tolist()==[keys.index(key)] and abs(diff[keys.index(key)])==1,(kind,h,k,key,g,r)
    scores=[]
    sel=[retain(h,k,q) for q in keys]
    for v in counts:
        p=v/len(g)
        z=network(h,k,dict(zip([u for u,q in zip(keys,sel) if q],p[sel])))
        if do_lp:
            exact=lp(A,p,F)
            assert np.max(np.abs(exact-z))<2.e-8,(kind,h,k,key,g,r,exact,z)
            z=exact
        scores.append(z)
    distance=np.abs(scores[1]-scores[0])
    assert distance.max()>=1/3-1.e-9,(kind,h,k,key,g,r,scores)
    return dict(H=h,k=k,bit=key[0],lo=key[1],hi=key[2],template=kind,law1='|'.join(g),law2='|'.join(r),
                size=len(g),minimum1=scores[0][0],maximum1=scores[0][1],minimum2=scores[1][0],maximum2=scores[1][1],
                gap=distance.max(),lp=int(do_lp))


def main(hmax=9):
    rng=np.random.default_rng(SEED);random=[];witness=[];tic=time.time()
    for h in range(2,hmax+1):
        X=patterns(h);keys=queries(h);A=features(X,keys)
        for k in range(2,h+1):
            F=target(X,k)
            keep=np.array([retain(h,k,q) for q in keys])
            short=[q for good,q in zip(keep,keys) if good]
            for key in short:
                if key[1]!=key[2]:witness.append(witness_check(h,k,key,A,F,keys,True))
            for mode in ['diffuse','uniform','sparse3','sparse10','deterministic','product','mark_conditioned']:
                if mode=='diffuse':w=rng.random(len(X))
                elif mode=='uniform':w=np.ones(len(X))
                elif mode=='product':
                    theta=rng.uniform(.25,.75,size=h)
                    w=np.where(X,theta,1-theta).prod(1)
                elif mode=='mark_conditioned':
                    w=F*rng.uniform(.1,1,size=len(X))
                else:
                    n={'sparse3':3,'sparse10':10,'deterministic':1}[mode]
                    w=np.bincount(rng.integers(len(X),size=n),minlength=len(X)).astype(float)
                w=w/w.sum()
                p=np.clip(A@w,0,1);p[np.abs(p-1)<1.e-13]=1
                a=lp(A,p,F);b=lp(A[keep],p[keep],F);c=network(h,k,dict(zip(short,p[keep])))
                gap=max(abs(a-b).max(),abs(a-c).max())
                if gap>1.e-7:
                    np.savez(DST/'counterexample.npz',p=p,w=w,h=h,k=k,a=a,b=b,c=c)
                    raise AssertionError((h,k,mode,a,b,c))
                random.append(dict(H=h,k=k,mode=mode,full_min=a[0],full_max=a[1],
                    reduced_min=b[0],reduced_max=b[1],flow_min=c[0],flow_max=c[1],gap=gap))
        print(h,len(random),'laws',len(witness),'witnesses','sec',round(time.time()-tic,2),flush=True)
    for name,obj in [('joint_results',random),('witness_results',witness)]:
        with (DST/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=obj[0]);w.writeheader();w.writerows(obj)
    print('max_random_gap',max(x['gap'] for x in random),'min_witness_gap',min(x['gap'] for x in witness))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 9)
