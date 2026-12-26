"""Independent, no-weights checks for the AK and AM fixed-slot interventions.
Run in project root. With saved aggregates present, additionally audits those tables."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
from pathlib import Path
from scipy.special import softmax,log_softmax
import csv
from hashlib import sha256

FILES=Path('reports/native')
OUT=Path(__file__).resolve().parent


def synthetic():
    r=np.random.default_rng(763220)
    B,T,G,M,D,F=3,21,3,4,8,19
    H=G*M
    q=r.normal(size=(B,T,H,D))
    k,v=r.normal(size=(2,B,T,G,D))
    O=r.normal(size=(H,D,F))
    repeat=lambda x:np.repeat(x,M,axis=-2)
    def attention(K,V):
        z=np.einsum('bihd,bjhd->bihj',q,repeat(K))/np.sqrt(D)
        z=np.where((np.arange(T)[:,None]>=np.arange(T))[None,:,None,:],z,-np.inf)
        a=softmax(z,axis=-1)
        w=np.einsum('bihj,bjhd->bihd',a,repeat(V))
        return w[:,1:],a[:,1:,:,0]
    v0=repeat(v)[:,0:1]
    y,p=attention(k,v)
    rest=(y-p[...,None]*v0)/(1-p[...,None])
    for groups in (1,3):
        dk,dv=r.normal(size=(2,G,D))
        dv[groups:]=0
        K=k.copy();K[:,0]+=dk
        V=v.copy();V[:,0]+=dv
        yk,pk=attention(K,v)
        yv,pv=attention(k,V)
        ykv,pkv=attention(K,V)
        dr=repeat(dv)
        np.testing.assert_array_equal(p,pv)
        np.testing.assert_array_equal(pk,pkv)
        lhs=ykv-y
        rhs=(pk-p)[...,None]*(v0-rest)+pk[...,None]*dr
        interaction=(pk-p)[...,None]*dr
        np.testing.assert_allclose(lhs,rhs,atol=1.e-12)
        np.testing.assert_allclose(ykv-yk-yv+y,interaction,atol=1.e-12)
        A=np.einsum('bihd,hdf->bif',yv-y,O).reshape(-1,F)
        P=p.reshape(-1,H)
        W=np.einsum('hd,hdf->hf',dr,O)
        np.testing.assert_allclose(A,P@W,atol=1.e-12)
        rank=int(np.linalg.matrix_rank(A,tol=1.e-10))
        assert rank==groups*M
        cal=P[:10].mean(0)
        obs=A[10:]
        ave=P[10:].mean(0)
        cov=np.cov(P[10:],rowvar=False,bias=True)
        sse=((obs-cal@W)**2).sum()/len(obs)
        irreducible=np.trace(W.T@cov@W)
        shift=np.linalg.norm((ave-cal)@W)**2
        np.testing.assert_allclose(sse,irreducible+shift,atol=1.e-12)
        print(f"groups={groups} projected_rank={rank} local_change_error={abs(lhs-rhs).max():.4g} "
              f"constant_mse_identity_error={abs(sse-irreducible-shift):.4g}")
    y,t=r.normal(size=(2,100,23))
    z=y+r.normal(size=y.shape)
    p=softmax(y,axis=1); teacher=softmax(t,axis=1)
    def kl(a,b):return (softmax(a,axis=1)*(log_softmax(a,axis=1)-log_softmax(b,axis=1))).sum(1)
    delta=z-y;delta-=delta.mean(1,keepdims=True)
    b=.25*(delta**2).sum(1)
    identity=kl(t,z)-kl(t,y)-kl(y,z)-((p-teacher)*delta).sum(1)
    assert np.all(kl(y,z)<=b+1.e-12)
    assert abs(identity).max()<1.e-12
    print(f"KL identity error={abs(identity).max():.4g}, largest KL/bound={max(kl(y,z)/b):.4g}")


def read(path):
    print(path,sha256(path.read_bytes()).hexdigest())
    with path.open() as file:return list(csv.DictReader(file))


def decomposed(path):
    rows=read(path)
    calib={(t['step'],t['block']):t for t in rows if t['text']=='random24'}
    records=[]
    for r in rows:
        if r['text']=='random24':continue
        ref=calib[(r['step'],r['block'])]
        energy,coh,err,cs=[float(r[k]) for k in ('energy','coherent','atten_err','atten_cos')]
        ratio=float(ref['energy'])*float(ref['coherent'])**.5/energy
        intrinsic=1-coh
        shift=coh+ratio**2-2*ratio*coh**.5*cs
        oracle_rate=coh**.5*cs/ratio
        oracle_residual=1-coh*cs**2
        # Two separate FP32 mean/projection calculations can differ at roundoff scale.
        np.testing.assert_allclose(shift+intrinsic,err**2,atol=2.e-7,rtol=2.e-7)
        assert shift>=-1.e-6 and oracle_residual>=intrinsic-1.e-6
        records.append(dict(text=r['text'],step=r['step'],block=r['block'],energy_squared=energy**2,
                            local_variance_fraction=intrinsic,transfer_shift_fraction=shift,
                            noise24_gain_fraction=1-err**2,oracle_rescale=oracle_rate,
                            oracle_rescaled_gain_fraction=1-oracle_residual,oracle_mean_gain_fraction=coh))
    for label in dict.fromkeys(t['text'] for t in records):
        sample=[r for r in records if r['text']==label]
        vals=np.stack([[r[k] for k in ('energy_squared','local_variance_fraction','transfer_shift_fraction',
                       'noise24_gain_fraction','oracle_rescaled_gain_fraction','oracle_mean_gain_fraction')] for r in sample])
        print(label,'stacked variance, shift, recovered, rescaled*, oracle*',
              ' '.join(f'{v:.5f}' for v in np.average(vals[:,1:],axis=0,weights=vals[:,0])))
    with (OUT/'am-shift.csv').open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=records[0].keys());w.writeheader();w.writerows(records)


def attribution(path):
    npz=path/'noise-8.npz'
    print(npz,sha256(npz.read_bytes()).hexdigest())
    with np.load(npz) as a:
        val=a['integrated'].sum(-1)
        g=a['base']-a['full']
        assert np.array_equal(a['u'],np.random.default_rng(421).integers(128000,size=(1,24)))
        gap=abs(val.sum()-g)/abs(g)
        assert gap<.01 and val.shape==(5,2,2,3)
        idx=np.stack(np.unravel_index(np.argsort(-val.ravel())[:4],val.shape),axis=1)
        assert np.array_equal(idx,[[0,0,1,1],[1,0,1,1],[2,0,1,1],[1,1,1,2]])
        print(f"AK quadrature nodes={len(a['samples'])} abs_frac_error={gap:.7g} "
              f"noise_top4_share={np.sort(val.ravel())[-4:].sum()/val.sum():.7f}")
    table=read(path/'pilot-8'/'summary.csv')
    s={r['treatment']:float(r['kl']) for r in table if r['method']=='switch'}
    gain=lambda k:s['raw']-s[k]
    for key in ('all','first-4','skip-4','v','k','invert-4'):
        print(f"AK {key}: gain={gain(key):.7f} fraction_of_all={gain(key)/gain('all'):.7f}")
    for a,b in (('first-4','skip-4'),('k','v')):
        print(f"AK {a}+{b} nonadditivity={gain('all')-gain(a)-gain(b):.7f}")


if __name__=='__main__':
    synthetic()
    corr=FILES/'transmit'/'effects.csv'
    if corr.exists():decomposed(corr)
    switch=FILES/'switch'
    if (switch/'pilot-8'/'summary.csv').exists():attribution(switch)
