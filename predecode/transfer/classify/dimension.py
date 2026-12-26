"""Channel-width change with four pairs per synthetic map and fresh source draws."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import itertools,csv,time
from density import (np,t,noise,blocks,norm,stats,moments,swaps,cifar100,
                     OUT,SEEDS,CNN,index,align,ARCH)
C=(8,16,24,32,40,48)
RATIOS=np.array([.5,.75,1.,1.25,1.5,2.,4.])
RIDGE=np.array([.001,.1])
DRAWS=(74028,74032,74033,74034,74035)
PERM=np.array(list(itertools.permutations(range(4))))


def write(rows,dest):
    with (OUT/dest).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def kernels(source,perm,channels):
    c=len(channels);d=2*c
    counts=(RATIOS*(c/2)).astype(int)
    tables=[];ranks=[]
    for n in counts:
        # Use full map normalization before taking a nested subset of features.
        x=norm(source[None,:n])[0]
        all_pairs=[]
        for j in range(4):
            q=np.take_along_axis(blocks(x,j),perm[:n,j,:4,None],1)
            all_pairs.append(q.reshape(-1,2,48)[:, :, channels].reshape(-1,d).astype(float))
        x=np.stack(all_pairs)
        mu=x.mean(1);centered=x-mu[:,None]
        cov=centered.transpose(0,2,1)@centered/(4*n)
        e,V=np.linalg.eigh(cov)
        lam=RIDGE[:,None,None]*np.maximum(e.mean(),1.e-12)
        scale=1./(e[None]+lam)
        effective=scale.sum(2)**2/(scale**2).sum(2)
        assert np.min(effective)>=1.-1.e-8 and np.max(effective)<=d+1.e-8
        aug=np.concatenate([np.broadcast_to(np.eye(d),cov.shape),-mu[:,:,None]],-1)
        rot=V.transpose(0,2,1)@aug
        K=rot.transpose(0,2,1)[None]@(rot[None]*scale[:,:,:,None])
        tables.append(K);ranks.append(effective)
    return np.stack(tables),np.stack(ranks)


def evaluate(W,obs,channels,pi,sign):
    idx=np.r_[channels,channels+48,96]
    Y=obs[:,:,idx,:][:,:,:,idx]
    n,g=Y.shape[:2];L=4
    K=W.reshape(-1,4,len(idx),len(idx))
    design=np.stack([K,swaps(K)]).reshape(2*len(K)*L,-1)
    f,r=(design@Y.reshape(n*L,-1).T).reshape(2,len(K),L,n,L).transpose(0,1,3,2,4)
    costs=np.minimum(f,r)[:,:,np.arange(L)[None,:],PERM].sum(3)
    order=PERM[costs.argmin(2)]
    ori=np.take_along_axis(f>r,order[:,:,:,None],3)[...,0]
    axis=order==np.argsort(pi,axis=1)[None]
    exact=axis&(ori==sign[None])
    return np.stack([exact.all(2),axis.all(2),exact.sum(2)],2).astype('int8').reshape(7,2,n,3)


@t.inference_mode()
def run():
    values=t.from_numpy(cifar100())
    for seed in SEEDS:
        net=CNN(12,10,False)
        net.load_state_dict(t.load(ARCH/f'tree-cifar-{seed}.pt',map_location='cpu',weights_only=True)['cnn']);net.eval()
        with np.load(OUT/f'noise-cifar100-{seed}-8-4.npz') as prev:rows,pi,sg=[prev[k] for k in ('rows','permutations','signs')]
        data=values.index_select(0,t.from_numpy(rows[:,:4].reshape(-1)))
        y=dict(stats(net,data))[8].reshape(len(rows),4,16,48)
        mapped=np.stack([index(a,s) for a,s in zip(pi,sg)])
        obs=[]
        for start in range(0,len(rows),32):
            sl=slice(start,start+32)
            obs.append(moments(norm(align(y[sl],mapped[sl]))))
        obs=np.concatenate(obs)
        for draw in DRAWS:
            out=OUT/f'dimension-{seed}-{draw}.npz'
            if out.exists():continue
            noise.FIELD_SEED=draw
            field=noise.fields(256,1.,.85)
            ref=dict(stats(net,field))[8]
            order=np.random.default_rng(draw+52784).random((256,4,8)).argsort(axis=2)
            permutation=np.random.default_rng(draw+3598).permutation(48)
            scores=[];ranks=[]
            for c in C:
                selection=np.sort(permutation[:c])
                W,r=kernels(ref,order,selection)
                x=evaluate(W,obs,selection,pi,sg)
                scores.append(x);ranks.append(r)
            if draw==74028:
                with np.load(OUT/f'density-{seed}-{draw}.npz') as prev:
                    common=[i for i,r in enumerate(RATIOS) if int(24*r) in prev['counts']]
                    assert common==[0,2,5,6]
                    positions=[list(prev['counts']).index(int(24*RATIOS[i])) for i in common]
                    target=prev['summary'][1,positions][:,[0,2],:,:3]
                    assert np.array_equal(target,scores[-1][common])
            np.savez_compressed(out,draw=draw,seed=seed,channels=C,permutation=permutation,ratio=RATIOS,
                                ridge=RIDGE,scores=np.stack(scores),effective_rank=np.stack(ranks))
            print('saved',seed,draw,flush=True)
        del obs


def audit():
    scores=[];ranks=[]
    for seed in SEEDS:
        for draw in DRAWS[1:]:
            with np.load(OUT/f'dimension-{seed}-{draw}.npz') as raw:
                assert np.array_equal(raw['channels'],C) and np.array_equal(raw['ratio'],RATIOS)
                assert np.array_equal(raw['ridge'],RIDGE) and int(raw['seed'])==seed and int(raw['draw'])==draw
                assert np.array_equal(np.sort(raw['permutation']),np.arange(48))
                scores.append(raw['scores']);ranks.append(raw['effective_rank'])
    X=np.stack(scores).reshape(2,4,len(C),7,2,588,3)
    R=np.stack(ranks).reshape(2,4,len(C),7,2,4)
    assert (X[...,0]==(X[...,2]==4)).all() and (X[...,0]<=X[...,1]).all()
    rows=[];effects=[]
    rng=np.random.default_rng(411679)
    W=rng.multinomial(588,np.full(588,1/588),size=10000)/588
    for i,c in enumerate(C):
        for j,ratio in enumerate(RATIOS):
            for m,ridge in enumerate(RIDGE):
                z=X[:,:,i,j,m].mean((0,1,2))
                r=R[:,:,i,j,m].mean()
                rows.append(dict(channels=c,dimension=2*c,ratio=ratio,examples=int(c*ratio/2),
                                 ridge=ridge,exact=100*z[0],order=100*z[1],bit_sign=25*z[2],
                                 effective_rank=r,rank_fraction=r/(2*c)))
        center=X[:,:,i,2,0,:,0].astype(float)
        active=X[:,:,i,:,:,:,0]
        for tag,j,m in [('half',0,0),('twice',5,0),('ridge',2,1)]:
            v=(active[:,:,j,m]-center)*100.
            lo,hi=np.percentile(W@v.mean((0,1)),[2.5,97.5])
            effects.append(dict(channels=c,contrast=tag,center=100*center.mean(),difference=v.mean(),lo=lo,hi=hi,
                                positive_draws=(v.mean((0,2))>0).sum(),seed173=v[0].mean(),seed821=v[1].mean()))
        print('channels',c,'curve',np.round(active[:,:,:,0].mean((0,1,3))*100.,2),
              'R/d',np.round(R[:,:,i,:,0].mean((0,1,3))/(2*c),2),flush=True)
    write(rows,'dimension_means.csv');write(effects,'dimension_effects.csv')

if __name__=='__main__':run();audit()
