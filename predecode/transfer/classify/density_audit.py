"""Evaluate post-hoc pair-density contrasts by physical groups and independent reference draws."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv
import numpy as np
BASE=Path('results/classify')
SEEDS=(173,821)
DRAWS=(74027,74028,74029,74030,74031)
def write(rows,dest):
    with (BASE/dest).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def run():
    data=[];ranks=[];ratios=[]
    for seed in SEEDS:
        for draw in DRAWS:
            with np.load(BASE/f'density-{seed}-{draw}.npz') as raw:
                n=raw['counts'];pairs=raw['pairs'];ridge=raw['ridge']
                x=raw['summary'].astype(float);g=raw['numerical_rank'];r=raw['condition']
                assert x.shape==(3,25,4,588,4) and g.shape==(3,25,4) and r.shape==(3,25,4,4)
                assert np.array_equal(pairs,[8,4,2]) and np.allclose(ridge,[.001,.01,.1,1.])
                assert (g<=np.minimum(96,n[None,None,:,None]*pairs[None,:,None,None]-1)).all()
                assert np.all(r>=1.) and np.isfinite(r).all()
                assert np.isin(x[...,[0,1,3]],(0,1)).all() and (x[...,2]>=0).all() and (x[...,2]<=4).all()
                assert (x[...,0]<=x[...,1]).all() and (x[...,0]==(x[...,2]==4)).all()
                data.append(x);ranks.append(g);ratios.append(r)
    shape=(len(SEEDS),len(DRAWS))
    Y=np.stack(data).reshape(*shape,*data[0].shape)
    Z=np.stack(ranks).reshape(*shape,*ranks[0].shape)
    A=np.stack(ratios).reshape(*shape,*ratios[0].shape)
    out=[];effects=[];summary=[]
    rng=np.random.default_rng(411678)
    W=rng.multinomial(588,np.full(588,1/588),size=10000)/588
    for part,scope in [('initial',slice(0,1)),('additional',slice(1,None))]:
        for j,h in enumerate(pairs):
            size=96//h
            y=Y[:,scope,j];rank=Z[:,scope,j];condition=A[:,scope,j]
            # models, draws, n, ridge, target groups, metrics
            for i,k in enumerate(n):
                for m,z in enumerate(ridge):
                    X=y[:,:,i,m]
                    av=X.mean((0,1,2))
                    out.append(dict(panel=part,pairs=h,examples=k,observations=h*k,ratio=k/size,ridge=z,
                                    exact=100*av[0],order=100*av[1],bit_sign=25*av[2],ties=100*av[3],
                                    rank_mean=rank[:,:,i].mean(),condition_median=np.median(condition[:,:,i,m]),
                                    seed173_exact=100*X[0,...,0].mean(),seed821_exact=100*X[1,...,0].mean()))
            center=list(n).index(size);left=list(n).index(size//2);right=list(n).index(2*size)
            active=y[...,0]*100.
            local=active[:,:,:,0].mean((0,1,3))
            region=np.flatnonzero((n>=size/2)&(n<=size*2));i=region[local[region].argmin()]
            row=dict(panel=part,pairs=h,nominal=size,half_pct=local[left],center_pct=local[center],twice_pct=local[right],
                     minimum_location=n[i],minimum_pct=local[i],ridge_center_pct=active[:,:,center,2].mean())
            hits=[]
            for name,q in [('half_minus_center',active[:,:,left,0]),('twice_minus_center',active[:,:,right,0]),
                           ('ridge_minus_center',active[:,:,center,2])]:
                d=q-active[:,:,center,0];v=d.mean((0,1))
                lo,hi=np.percentile(W@v,[2.5,97.5])
                hits.append(v.mean()>0.)
                effects.append(dict(panel=part,pairs=h,contrast=name,difference=v.mean(),lo=lo,hi=hi,
                                    positive_ref_seeds=int((d.mean((0,2))>0).sum()),ref_seeds=d.shape[1],
                                    seed173=d[0].mean(),seed821=d[1].mean()))
            row['direction_success']=all(hits);summary.append(row)
            print(part,h,'expected',size,'minimum',n[i],'rates %.2f %.2f %.2f ridge %.2f'%
                  (local[left],local[center],local[right],row['ridge_center_pct']),'passed',row['direction_success'])
    write(out,'density_means.csv');write(effects,'density_effects.csv');write(summary,'density_summary.csv')
    print('verified',len(out),'profiles',len(effects),'effects',len(summary),'summary records')
if __name__=='__main__':run()
