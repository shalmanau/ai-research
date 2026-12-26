"""Estimate routes for trained image classifiers from 16 unlabeled tensor examples."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
import numpy as np
from pathlib import Path
import math,sys,time,csv
from spatial import OUT,address,symmetries
from photo import samples,format_values,index,inverse,score,bank,orient,moments,TASKS,FRAMES
from energy import write

def programs(full):
    """Compress physical address lists to a bit order and bit orientation array."""
    L=full.shape[-1].bit_length()-1
    base=full[...,0]
    shifts=full[...,1<<np.arange(L)]^base[...,None]
    order=np.rint(np.log2(shifts)).astype(int)
    assert np.array_equal(1<<order,shifts) and (np.sort(order,axis=-1)==np.arange(L)).all()
    sign=(base[...,None]>>order)&1
    return order,sign
def make_address(order,sign):
    L=order.shape[-1];bits=np.arange(1<<L)
    idx=np.zeros(order.shape[:-1]+(1<<L,),dtype=np.int32)
    for bit in range(L):
        idx|=((((bits>>bit)&1)^sign[...,bit,None])<<order[...,bit,None]).astype(np.int32)
    return idx
def selected_cost(CF,CR,order,sign):
    L=order.shape[-1]
    row=np.arange(len(CF))[:,None,None]
    pos=np.arange(L)[None,None,:]
    return np.where(sign,CR[row,pos,order],CF[row,pos,order]).sum(-1)
def cheap_map(observed,templates):
    """Gaussian position templates resolve the eight symmetries after geometry induction."""
    mu,var=templates
    y=observed.astype('float32')/127.5-1
    return y.mean(1),(y*y).mean(1)
def likelihood(group,refs,layouts):
    B=np.arange(len(layouts))[:,None,None]
    ym,ys=group
    xmu,sigma=refs
    out=[]
    for i in range(layouts.shape[1]):
        q=layouts[:,i]
        term=(ys[B[:,0],q]-2*ym[B[:,0],q]*xmu[None])/sigma[None]
        out.append(term.mean((1,2)))
    return np.stack(out,1)
def prototypes(raw):
    x=raw.astype('float32')/127.5-1
    return x.mean(0),x.var(0)+.01

def routes(task,mode,ref,test,padded=False):
    train=format_values(ref,mode);x=format_values(test,mode)
    L=x.shape[1].bit_length()-1
    source='boundary' if padded else 'spatial'
    suffix='zero' if padded else ''
    file=OUT/f'{source}-{task}-{mode}.npz'
    with np.load(file) as data:
        rows,pi,sign,d=[data[k] for k in ('rows','permutations','signs','learned')]
    n=len(rows);d4=symmetries(L//2)
    ref_start=time.process_time_ns()
    model=bank(np.concatenate([moments(part.reshape(-1,16,*part.shape[1:])) for part in np.array_split(train,16)]))
    basis=prototypes(train)
    ref_ms=(time.process_time_ns()-ref_start)/1e6
    idx=np.stack([index(a,s) for a,s in zip(pi,sign)])
    t16=d[:,2]
    base=make_address(t16[:,2:2+L],t16[:,2+L:2+2*L])
    first=make_address(d[:,0,2:2+L],d[:,0,2+L:2+2*L])
    results={};costs=[]
    for ib in range(0,n,16):
        ix=slice(ib,ib+16);m=len(rows[ix])
        # Only the 16 calibration signals are visible to alignment methods.
        raw=x[rows[ix,:16]]
        incoming=np.take_along_axis(raw,idx[ix,None,:,None],axis=2)
        candidates=base[ix][:,d4]
        qmean=first[ix][:,d4]
        a,t=programs(candidates)
        assert np.array_equal(make_address(a,t),candidates)
        pred=dict(unadjusted=np.broadcast_to(np.arange(1<<L),(m,1<<L)),
                  dp=base[ix],dp1=first[ix])
        t0=time.process_time_ns()
        obs=moments(incoming)
        t1=time.process_time_ns()
        bank_cost=score(obs,model)
        t2=time.process_time_ns()
        for name,(plus,minus) in bank_cost.items():
            selected=np.stack([inverse(*orient(p,r)) for p,r in zip(plus,minus)])
            pred[name]=selected
            if name in ('directed','lda-low','regular'):
                loss=selected_cost(plus,minus,a,t)
                pred['dp-'+name]=candidates[np.arange(m),loss.argmin(1)]
        t3=time.process_time_ns()
        template=likelihood(cheap_map(incoming,basis),basis,candidates)
        pred['dp-position']=candidates[np.arange(m),template.argmin(1)]
        t4=time.process_time_ns()
        template1=likelihood(cheap_map(incoming[:,:1],basis),basis,qmean)
        pred['dp1-position']=qmean[np.arange(m),template1.argmin(1)]
        costs.append([m,(t1-t0)/1e6,(t2-t1)/1e6,(t3-t2)/1e6,(t4-t3)/1e6])
        for method,layout in pred.items():
            order,c=programs(layout)
            assert np.array_equal(layout,make_address(order,c))
            results.setdefault(method,[]).append(np.concatenate([order,c],1).astype('int8'))
    programs_by_method={name:np.concatenate(seq) for name,seq in results.items()}
    stats=[];outputs={};timing=np.asarray(costs)
    with np.load(OUT/f'photo-{task}-{mode}.npz') as prev:
        for name,p in programs_by_method.items():
            address=make_address(p[:,:L].astype(int),p[:,L:].astype(int))
            actual=np.take_along_axis(idx,address,1)
            exact=np.all(actual==np.arange(1<<L),1)
            geom=np.any(np.all(d4[None]==actual[:,None],2),1)
            same_order=(pi[np.arange(n)[:,None],p[:,:L]]==np.arange(L)).all(1)
            if name in prev:
                assert np.array_equal(exact,prev[name][:,1])
                assert np.array_equal(same_order,prev[name][:,0])
            stat=dict(task=task,mode=mode,method=name,groups=n,order_pct=100*same_order.mean(),full_pct=100*exact.mean(),
                      d4_pct=100*geom.mean(),ref_cost_all_ms=ref_ms,template_cpu_ms=timing[:,4].sum()/n)
            stats.append(stat);outputs[name]=np.stack([exact,geom,same_order],1)
        np.savez_compressed(OUT/f'classes{suffix}-{task}-{mode}.npz',**programs_by_method,rows=rows,
                            permutations=pi,signs=sign,costs=timing)
        np.savez_compressed(OUT/f'arrange{suffix}-{task}-{mode}.npz',**outputs)
    print(task,mode,'full and geometry',[(r['method'],round(r['full_pct'],2),round(r['d4_pct'],2)) for r in stats
          if r['method'] in ('directed','lda-low','dp','dp-directed','dp-lda-low','dp-position','dp1-position')],flush=True)
    return stats
if __name__=='__main__':
    rows=[]
    pad='--padded' in sys.argv
    tasks=[name for name in sys.argv[1:] if name!='--padded']
    for name in tasks or (['fashion'] if pad else TASKS):
        ref,te=samples(name)
        for mode in FRAMES:
            rows.extend(routes(name,mode,ref,te,pad))
            write(rows,'arrangezero.csv' if pad else 'arrange.csv')
