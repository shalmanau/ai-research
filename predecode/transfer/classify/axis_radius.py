"""Minimum-moment-change certificate for one fixed layout decision."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import itertools,math,csv
import numpy as np
from axis_adapter import choose
from axis_early import BASE,SEEDS,KS,adapt,route,use,save
from axis_envelope import envelope


def project(a):
    c=(a.shape[-1]-1)//2
    z=a.copy()
    z[...,:c,:c]=.5*(a[...,:c,:c]-a[...,c:2*c,c:2*c])
    z[...,c:2*c,c:2*c]=-z[...,:c,:c]
    v=.5*(a[...,:c,-1]-a[...,c:2*c,-1])
    z[...,:c,-1]=z[...,-1,:c]=v
    z[...,c:2*c,-1]=z[...,-1,c:2*c]=-v
    z[...,-1,-1]=0.
    return z


def signed(w):
    c=(w.shape[-1]-1)//2
    p=np.r_[np.arange(c,2*c),np.arange(c),2*c]
    return np.stack([w,w[:,p][:,:,p]],1)


def edges(w,cost,orders,signs):
    # row i of 'orders' is the measured axis currently assigned reference i
    n,L=orders.shape
    oriented=signed(w)
    proj=project(oriented).reshape(L,2,-1)
    norms=np.linalg.norm(proj[:,:,None,None,:]-proj[None,None,:,:,:],axis=-1)
    lengths=norms[np.arange(L)[None],signs]
    scores=cost.transpose(0,3,2,1)[np.arange(n)[:,None],orders]
    selected=scores[np.arange(n)[:,None],np.arange(L)[None],np.arange(L)[None],signs]
    diff=scores-selected[:,:,None,None]
    return diff,lengths


def radius(w,cost,orders,signs,iterations=40):
    """Cost [batch,orientation,reference,observed], mappings [batch,L]."""
    d,a=edges(w,cost,orders,signs)
    n,L=orders.shape
    idx=np.arange(n)[:,None],np.arange(L)[None],np.arange(L)[None],1-signs
    # Zero projected length on a sign edge implies a permanent tie on that axis.
    single=np.divide(d[idx],a[idx],out=np.zeros_like(d[idx]),where=a[idx]>0.)
    upper=single.min(1).clip(min=0.)
    hi=upper.copy()
    lo=np.zeros_like(hi)
    for _ in range(iterations):
        mid=.5*(hi+lo)
        graph=(d-mid[:,None,None,None]*a).min(-1)
        for k in range(L):
            graph=np.minimum(graph,graph[:,:,k,None]+graph[:,None,k,:])
        negative=np.diagonal(graph,axis1=-2,axis2=-1).min(-1)<0
        hi=np.where(negative,mid,hi)
        lo=np.where(negative,lo,mid)
    return (hi+lo)/2.,upper


def check():
    rng=np.random.default_rng(108747);count=0
    for L in range(1,6):
        c=3;q=c*2+1
        assignments=np.asarray(list(itertools.permutations(range(L))))
        orient=np.asarray(list(itertools.product((0,1),repeat=L)))
        p=np.repeat(assignments,len(orient),0);s=np.tile(orient,(len(assignments),1))
        ns=1<<L
        for run in range(8):
            w=rng.normal(size=(L,q,q));w=w@w.transpose(0,2,1)
            assert np.allclose(project(project(w)),project(w))
            x=rng.normal(size=(4,ns,c));M=[]
            for j in range(L):
                a=x.reshape(4,-1,2,1<<j,c).transpose(0,1,3,2,4).reshape(-1,2*c)
                a=np.column_stack([a,np.ones(len(a))]);M.append(a.T@a/len(a))
            M=np.asarray(M)
            W=signed(w)
            cost=np.einsum('isxy,jxy->sij',W,M)
            layout=choose(*cost)
            o=np.asarray(layout.order);t=np.asarray(layout.directions)
            d,a=edges(w,cost[None],o[None],t[None])
            dx=d[0,np.arange(L),p,s].sum(1)
            ax=a[0,np.arange(L),p,s].sum(1)
            ratios=np.divide(dx,ax,out=np.full_like(ax,np.inf),where=ax>0.)
            best=ratios.argmin();v=ratios[best]
            found,up=radius(w,cost[None],o[None],t[None])
            assert np.isclose(found[0],v,rtol=1.e-7,atol=1.e-9) and found[0]<=up[0]+1.e-9
            delta=W[p[best],s[best]]-W[np.arange(L),t]
            step=project(delta)
            lengths=np.linalg.norm(step,axis=(1,2))[:,None,None]
            direction=np.divide(step,lengths,out=np.zeros_like(step),where=lengths>0.)
            assert np.allclose(direction,project(direction))
            # Verify equality at the boundary, strict reversal just beyond it.
            for factor in (.99,1.,1.01):
                loss=np.sum(delta*(M[o]-v*factor*direction))
                assert np.isclose(loss,dx[best]*(1-factor),rtol=1.e-7,atol=1.e-8)
            count+=1
    print('verified',count,'complete enumerations and explicit boundary witnesses')


def collect(task,cut):
    all_data=[];all_conf=[];stats=[]
    for seed in SEEDS:
        data=[];scores=[]
        with np.load(BASE/f'noise-prior-{seed}-{cut}.npz') as raw:w=raw['a1.0-c85']
        for k in KS:
            with np.load(BASE/f'noise-bits-{task}-{seed}-{cut}-{k}.npz') as raw:
                c=raw['primary_costs'];order=raw['order'][:,1,0];signs=raw['signs'][:,1,0].astype(int)
            with np.load(BASE/f'noise-{task}-{seed}-{cut}-{k}.npz') as raw:
                i=raw['methods'].tolist().index('a1.0-c85')
                assert np.array_equal(np.column_stack([order,signs]),raw['program'][:,i])
                exact=(order==np.argsort(raw['permutations'],axis=1)).all(1)&(signs==raw['signs']).all(1)
                agree=raw['original'].argmax(1)==raw['answers'][:,i].argmax(1)
            est,local=radius(w,c,order,signs)
            assert np.isfinite(est).all() and (est>0).all() and (est<=local+1.e-8).all()
            sign_event=np.isclose(est,local,rtol=1.e-6,atol=1.e-10)
            stats.append(dict(task=task,seed=seed,cut=cut,examples=k,groups=len(est),
                              closest_sign_pct=100*sign_event.mean(),median_radius=np.median(est),
                              median_good=np.median(est[exact]) if exact.any() else '',
                              median_error=np.median(est[~exact]) if not exact.all() else ''))
            data.append(np.column_stack([exact,agree])*100.)
            scores.append(np.sqrt(k)*est)
        all_data.append(np.stack(data,1));all_conf.append(np.stack(scores,1))
    return np.stack(all_data),np.stack(all_conf)[...,None],stats


def main():
    check()
    rows=[];stats=[]
    rng=np.random.default_rng(14786)
    W=np.vstack([np.ones(588),rng.multinomial(588,np.full(588,1/588),size=10000)])/588
    for cut in (4,8):
        train,conf,sub=collect('cifar',cut)
        stats+=sub
        threshold=adapt(train,conf)
        data,score,sub=collect('cifar100',cut)
        stats+=sub
        stop=route(score[...,0]>=threshold)
        outcomes=use(data,stop)
        average=W@outcomes.mean(0)
        control=np.zeros_like(average)
        for j in range(len(SEEDS)):
            budgets=W@KS[stop[j]]
            values=(W@data[j].reshape(588,-1)).reshape(len(W),3,2)
            control+=envelope(budgets,values)/len(SEEDS)
        delta=average-control
        q=np.percentile(delta[1:],[2.5,97.5],axis=0)
        rec=dict(cut=cut,threshold=threshold,mean_examples=KS[stop].mean())
        for j,label in enumerate(('exact','agreement')):
            for suffix,v in zip(('', '_control', '_diff', '_lo', '_hi'),
                                (average[0,j],control[0,j],delta[0,j],*q[:,j])):
                rec[label+suffix]=v
        print(cut,'stopped',KS[stop].mean(),'exact and agreement',average[0],'gain',delta[0])
        rows.append(rec)
    save(rows,'axis_radius.csv');save(stats,'axis_radius_events.csv')

if __name__=='__main__':main()
