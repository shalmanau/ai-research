"""Partial frame registration using only anonymous second moments on two domains.

A high-confidence subset is selected by voting across invariant similarity
channels. The support of an as-yet-unassigned pair is the nuclear norm after
rotating only the currently registered neighbors. Both the labels and the
unknown coupling are excluded from the fitting functions.
"""
from stabilize import *
from readjust import refine
def margin(x,p):
    n=len(p);i=np.arange(n)
    v=x[i,p]
    a=x.copy();a[i,p]=-np.inf
    return (v-np.maximum(a.max(1),a.max(0)[p]))
def propose(pairs):
    votes=[];prior=[]
    for A,B in pairs:
        X=list(map(invariant,A));Y=list(map(invariant,B))
        for mode,p,vals in quick(X,Y):
            votes.append(p)
        prior.extend(seeds(X,Y))
    n=len(votes[0]);a=np.arange(n)
    hist=np.zeros((n,n),'f')
    for p in votes:hist[a,p]+=1.
    vals=hist+.5*unit(sum(prior))
    p=mapping(vals)
    return p,vals[a,p]+.25*margin(vals,p),vals
def order(x,idx):
    return [a[idx][:,idx] for a in x]
def oriented(A,B,idx,jdx):
    a=order(A,idx);b=order(B,jdx)
    if a[0].shape[-1]>=32:
        # Dense Kronecker arrays exceed the local memory limit for d=32,64.
        from factored import factored_relay
        V,w,_=factored_relay(a,b)
    else:
        V,w,_=relay(a,b)
    return V,w
def spread(A,B,idx,jdx,V):
    n=len(A[0]);d=A[0].shape[-1]
    rect=lambda z:z.transpose(0,2,1,3).reshape(n*d,-1)
    z=np.zeros((n*d,n*d),'f')
    def energy(x):return np.sqrt((x*x).sum((1,2,3),keepdims=True)).clip(min=1e-8)
    for a,b in zip(A,B):
        x=a[:,idx].copy();y=b[:,jdx].copy()
        h=np.arange(len(idx))
        x[idx,h]=0;y[jdx,h]=0
        # Both endpoints are normalized over their visible edges, including zeroed self edges.
        x/=energy(x);y/=energy(y)
        z+=rect(x@V[None])@rect(y).T
    z=blocks(z/len(A),d)
    rank=np.linalg.svd(z,compute_uv=False).sum(2)
    return rank,z
def expand(A,B,pi,confidence,count=32,rounds=6,observer=None):
    n=len(pi);r=np.arange(n)
    for step in range(rounds):
        idx=confidence.argsort()[-count:]
        jdx=pi[idx]
        V,w=oriented(A,B,idx,jdx)
        score,blocks_xy=spread(A,B,idx,jdx,V)
        nxt=mapping(score);score_row=score[r,nxt]
        if observer:observer(step,idx,pi,nxt,w,score_row.mean(),V)
        if count>=n and np.array_equal(nxt,pi):break
        confidence=score_row+.5*margin(score,nxt)
        pi=nxt
        count=min(n,count*2)
    U,_=oriented(A,B,r,pi)
    return pi,U
def run(tag='sm',k=16,domain='sber',size=48,d=4,seed=713424):
    tic=time.monotonic();x=get(tag,'wiki',k,size);y=get(tag,domain,k,size)
    pairs=[]
    for prep in ['raw','diff','block','rms','diff-rms']:
        z=make_pair(process(x,prep),process(y,prep),d,seed)
        pairs.append(z[:2])
        if prep=='raw':A,B,src,tgt,perm,Q=z
        else:assert np.array_equal(perm,z[-2])
    n=len(perm);ar=np.arange(n);rows=[]
    def record(name,p,idx,w,objective,newP):
        rec=dict(tag=tag,k=k,domain=domain,n=size,d=d,seed=seed,method=name,groups=n,selected=len(idx),
               matched=int((perm[p[idx]]==idx).sum()),assigned=int((perm[p]==ar).sum()),
               eigenvalue=float(w),consistency=float(objective),next=int((perm[newP]==ar).sum()))
        rows.append(rec)
        print(name,rec['matched'],len(idx),rec['assigned'],round(w,3),round(objective,4),rec['next'],round(time.monotonic()-tic,2),flush=True)
        with open('results/cascade-'+tag+'-'+domain+'-'+str(size)+'.csv','w') as f:
            u=csv.DictWriter(f,fieldnames=rows[0]);u.writeheader();u.writerows(rows)
    p,c,v=propose(pairs)
    for z in [8,16,24,32,48,64,96,192,n]:
        record('votes-'+str(z),p,c.argsort()[-z:],0,0,p)
    maps={}
    for name,idxs in [('mix',[0,1]),('fine',[0]),('all',[0,1,2])]:
        AA=[v for j in idxs for v in pairs[j][0][-1:]]
        BB=[v for j in idxs for v in pairs[j][1][-1:]]
        for anchors in (32,12):
            cb=lambda j,I,p,r,w,o,V:record(f'{name}-{anchors}-{j}',p,I,w,o,r)
            loc,U=expand(AA,BB,p,c,anchors,observer=cb)
            U=project(U,src,(None,)+tuple(q[loc] for q in tgt[1:]))
            print(name,metrics(loc,U,perm,Q),flush=True)
            maps[name+'-'+str(anchors)]=loc
        np.savez_compressed('reports/links/cascade-'+tag+'-'+domain+'-'+str(size)+'.npz',**maps)
if __name__=='__main__':run()
