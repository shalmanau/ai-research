"""Detect mixed changes in log odds from precomputed KL and NLL, with no stored logits."""
import numpy as np
from pathlib import Path
import sys,csv
HERE=Path(__file__).resolve().parent
def mixed(z):return (z[3]-z[1])-(z[2]-z[0])
def identity(K,N,T):
    # Positive sign = log-odds lift for y above the weighted alternative.
    return mixed(K-N),-np.expm1(-T)
def describe(group,panel,k,n,t):
    eta,denom=identity(k,n,t)
    threshold=.01
    use=denom>=threshold
    assert use.sum()>0
    z=eta[use];d=denom[use]
    signed=z/d
    val=np.abs(signed)
    q=np.quantile(val,[.25,.5,.75,.9])
    med_vol=np.median(np.sqrt(d*(1-d))*val)
    result=dict(group=group,panel=panel,all=eta.size,n=len(z),fraction=float(use.mean()),
          delta_kl=mixed(k).mean(),delta_nll=mixed(n).mean(),delta_eta=eta.mean(),
          positive=float((z>0).mean()),mean_signed=signed.mean(),q25=q[0],median=q[1],q75=q[2],
          q90=q[3],mean=val.mean(),log2=float((val>np.log(2)).mean()),
          log1p1=float((val>np.log(1.1)).mean()),median_vol=med_vol)
    for err in (1.e-4,1.e-3):
        q=(-np.expm1(-t[use]-err))
        conservative=np.maximum(0,np.abs(z)-8*err)/q
        assert np.all(conservative<=val+1.e-12)
        result['median_at_'+str(err)]=np.median(conservative)
        result['log2_at_'+str(err)]=(conservative>np.log(2)).mean()
    print(group,panel,len(z),'mean eta %.4f, median %.4f, mean %.4f, >log2 %.4f, conservative %.4f'%(
         eta.mean(),result['median'],result['mean'],result['log2'],result['log2_at_0.001']))
    return result

def from_aq(tag,evaluate=describe):
    with np.load(HERE/f'aq-{tag}-paths.npz',allow_pickle=False) as f:
        assert f['axes'].tolist()[:2]==['kl','nll']
        assert f['labels'].tolist()==[f'{i:03b}' for i in range(8)]+['teacher']
        pos=f['position'];stats=f['stats'].astype('d')
        assert len(stats)==(6 if tag=='validation' else 8)
    for a,b in [(4,127)]+([(1024,2047)] if tag=='pg' else []):
        select=(pos>=a)&(pos<b)
        z=stats.transpose(1,0,2,3)[:,select]
        assert z.shape==(9,(123*6 if tag=='validation' else (8*32 if a==4 else 8*96)),4)
        assert np.all(z[8,:,0]==0)
        for label,idx in [('F,R',[0,6,1,7]),('K,R|V0',[0,4,1,5]),('V,R|K0',[0,2,1,3]),
                      ('K,V|R0',[0,4,2,6]),('K,V|R1',[1,5,3,7])]:
            yield evaluate('aq-'+tag+'-'+str(a),label,z[idx,:,0],z[idx,:,1],z[8,:,1])

def from_au(folder,smoke=False,evaluate=describe):
    for tag in (('test',) if smoke else ('book','test','news')):
        with np.load(folder/(tag+'.npz'),allow_pickle=False) as f:
            names=f['methods'].tolist();z=f['stats'].astype('d')
        assert len(set(names))==len(names)==29
        assert z.shape==(29,1 if smoke else (24 if tag=='book' else 48),6 if smoke else 95,4)
        assert np.allclose(z[names.index('full'),...,3],0,atol=.00001)
        t=z[names.index('full'),...,2]
        get=lambda a,b,c:names.index(f'F{a}R{b}D0B{c}')
        for label,f,beta in [('F,R','22',0),('K,R|V0','20',0),('V,R|K0','02',0),
                             ('AT+3,R','00',3),('AT-3,R','00',-3)]:
            idx=[get('00','00',0),get(f,'00',beta),get('00','22',0),get(f,'22',beta)]
            yield evaluate('au-'+tag,label,z[idx,...,3],z[idx,...,2],t)

def synthetic():
    # Non-interacting logits can give large sign reversals in both KL and NLL.
    # In 3 classes, let y=0 and move the two competitors in opposite directions.
    def lp(z):return z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
    T=lp(np.array([2.,0.,0.]))
    Z=np.array([[0.,2.,-2.],[0.,0.,0.],[0.,0.,0.],[0.,-2.,2.]])
    assert np.allclose(mixed(Z),0)
    K=(np.exp(T)*(T-lp(Z))).sum(-1);N=-lp(Z)[:,0]
    assert N[0]>N[1] and N[2]<N[3] and K[0]>K[1] and K[2]<K[3]
    assert abs(mixed(K-N))<1.e-12
    print('additive, sign reversal, KL',np.round(K,5),'NLL',np.round(N,5))
    rng=np.random.default_rng(69276)
    worst=0.
    num=0
    for v in [2,3,5,41,517,4021]:
        t=lp(2*rng.normal(size=(96,v)))
        p=np.exp(t)
        x=3*rng.normal(size=(4,96,v))
        L=lp(x)
        n=-L[:,:,0];k=(p*(t-L)).sum(-1)
        eta,d=identity(k,n,-t[:,0])
        b=eta/d
        direct=mixed(x)
        obs=direct[:,0]-(direct[:,1:]*np.exp(lp(t[:,1:]))).sum(-1)
        err=np.max(abs(obs-b));worst=max(worst,err)
        assert err<1.e-8
        assert np.all(abs(b)<=np.max(abs(direct[:,1:]-direct[:,:1]),axis=1)+1.e-8)
        sigma=np.sqrt((p*(direct-(p*direct).sum(1,keepdims=True))**2).sum(1))
        assert np.all(np.sqrt(p[:,0]*d)*abs(b)<=sigma+1.e-8)
        affine=x-np.array([1.,-1.,-1.,1.])[:,None,None]*direct/4.
        assert abs(mixed(affine)).max()<1.e-12
        if v==2:assert np.max(abs(abs(b)-(direct.max(1)-direct.min(1))))<1.e-8
        num+=len(b)
    print('synthetic',num,'max absolute deviation',worst)

if __name__=='__main__':
    synthetic()
    for arg in sys.argv[1:]:
        if arg=='smoke':
            list(from_au(HERE.parent/'reports/native/lock-smoke',True));continue
        if arg.startswith('au:'):
            prefix='au';rows=list(from_au(Path(arg[3:])))
        else:
            assert arg in ('pg','validation')
            prefix='aq-'+arg;rows=list(from_aq(arg))
        with (HERE/(prefix+'-interaction.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
