"""Audit free-running sequence statistics. A nonnegative whole-string overlap and a sequential one."""
from pathlib import Path
import numpy as np,csv,json,sys,math
from itertools import product
LABELS=('replay','raw9','raw8','raw7','lead8','lead7','calibrated','az8','feedback8')
SETS=('test','news','storytest')
NAMES=('string','accept','greedy','kl','one','log_probability','first_choice','accepted_tokens','greedy_tokens')
def dump(filename,rows):
    with open(filename,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def aggregate(obs):
    # Shape [method,prompt,draw,step,metric], draw zero always denotes greedy.
    lp,lq,kl,overlap,same,top=np.moveaxis(obs[:,:,1:],-1,0)
    ll=lq-lp
    whole=np.exp(np.minimum(np.cumsum(ll,-1),0))
    causal=np.exp(np.cumsum(np.minimum(ll,0),-1))
    greedy=np.cumprod(obs[:,:,0,:,5],-1)
    assert np.all(whole>=causal-1e-10)
    assert np.all(np.diff(causal,axis=-1)<=1e-12)
    return dict(string=whole.mean(2),accept=causal.mean(2),greedy=greedy,kl=np.cumsum(kl,-1).mean(2),
           one=overlap.mean(2),log_probability=np.cumsum(lq,-1).mean(2),first_choice=same.mean(2),
           accepted_tokens=np.cumsum(causal.mean(2),-1),greedy_tokens=np.cumsum(greedy,-1))
def exact():
    # 3 symbols, 5 steps with genuine interactions. Verify each identity by enumeration.
    rng=np.random.default_rng(108300)
    errs=[];B=3;N=5
    for run in range(10):
        P={};Q={}
        for i in range(N):
            for h in product(range(B),repeat=i):
                P[h]=rng.dirichlet(np.ones(B));Q[h]=P[h] if run==0 else rng.dirichlet(np.ones(B))
        leaves=list(product(range(B),repeat=N))
        a=np.zeros((1,1,1+len(leaves),N,6));base=[];target=[]
        for i,z in enumerate(leaves):
            p0=q0=1.
            for k,letter in enumerate(z):
                p=P[z[:k]];q=Q[z[:k]]
                a[0,0,i+1,k,:4]=[math.log(p[letter]),math.log(q[letter]),p@np.log(p/q),np.minimum(p,q).sum()]
                p0*=p[letter];q0*=q[letter]
            base.append(p0);target.append(q0)
        def step(h):
            return 1. if len(h)==N else sum(min(P[h][j],Q[h][j])*step(h+(j,)) for j in range(B))
        pp=np.array(base);qq=np.array(target)
        ll=a[0,0,1:,:,1]-a[0,0,1:,:,0]
        est=np.array([pp@np.exp(np.minimum(ll.sum(1),0)),pp@np.exp(np.minimum(ll,0).sum(1)),
                      pp@a[0,0,1:,:,2].sum(1)])
        true=np.array([1-np.abs(pp-qq).sum()/2,step(()),pp@np.log(pp/qq)])
        errs.append(float(abs(est-true).max()))
        assert est[0]+1e-12>=est[1]
        metric=aggregate(a)
        assert abs(metric['string'][0,0,-1]-np.minimum(1,qq/pp).mean())<1.e-12
    print('exact',len(errs),B**N,max(errs))
    assert max(errs)<1.e-12
def read(folder,tag,short=False):
    with np.load(folder/(tag+'.npz')) as z:
        a=z['stats'].astype('d');x=z['ids'];p=z['logp']
        assert tuple(z['methods'])==LABELS
    meta=json.load(open(folder/(tag+'.json')))
    n,r,h=(1,2,3) if short else (48,5,32)
    assert x.shape==p.shape==(n,r,h) and a.shape==(9,n,r,h,6)
    assert np.isfinite(a).all() and (x>=0).all() and x.max()<128256 and (p<=0).all()
    if not short:
        assert meta['source']==json.load(open('reports/native/generate/sources.json'))[tag]
        assert len({q[0] for q in meta['source']['origin']})==n
    assert np.all(a[...,0]==a[0,...,0])
    assert np.isin(a[...,4:],[0,1]).all() and a[...,2].min()>=-.00005
    assert np.abs(a[...,0]-p).max()<.003
    # FP32 log_softmax for the 128256-way replay on CPU can slightly overshoot.
    # Preserve the raw estimate. Only the identity run gets a rounding tolerance.
    assert a[...,3].min()>=0 and a[1:,...,3].max()<1.0001
    assert a[0,...,3].max()<1.0002
    print('raw replay mass',tag,float(a[0,...,3].max()),int((a[0,...,3]>1.0001).sum()))
    assert np.max(np.abs(a[0,...,2]))<.002
    # Conditional laws at step one are identical over the stochastic histories up to F32 accumulation.
    assert np.ptp(a[:,:,:,0,2],axis=2).max()<.002
    assert np.all(a[0,:,0,:,4]==a[0,:,0,:,5])
    print('verify',tag,'reference greedy mismatch',int((1-a[0,:,0,:,5]).sum()),'max KL',a[0,...,2].max(),'logp',np.max(np.abs(a[...,0]-p)))
    return a
def analyze(folder=Path('data/telling'),short=False):
    summaries=[];tests=[];other=[];audit=[]
    B=128 if short else 50000
    for seed,tag in enumerate(SETS[:1] if short else SETS):
        a=read(folder,tag,short)
        out=aggregate(a);n=a.shape[1];h=a.shape[3]
        rng=np.random.default_rng(133790+seed)
        W=rng.multinomial(n,[1/n]*n,B).astype('d')/n
        opt=3 if short else 16
        for i,key in enumerate(LABELS):
            for k in range(1,h+1):
                y={name:out[name][i,:,k-1] for name in NAMES}
                values={name:v.mean() for name,v in y.items()}
                summaries.append(dict(source=tag,method=key,n=n,step=k,**values))
                if k in [1,2,3,4,8,16,24,32]:
                    for name in ('string','accept','greedy','kl','one','accepted_tokens'):
                        v=y[name]
                        lo,hi=np.quantile(W@v,[.025,.975])
                        audit.append(dict(source=tag,method=key,horizon=k,metric=name,mean=v.mean(),lo=lo,hi=hi))
                if k!=opt:continue
                print(tag,key,*(round(values[z],4) for z in ('string','accept','greedy','kl','one')),flush=True)
        for ctrl in ['raw8','raw9','lead8','calibrated','feedback8']:
            for name in ('string','accept','greedy','kl','accepted_tokens'):
                X=out[name][LABELS.index('az8'),:,opt-1]
                Y=out[name][LABELS.index(ctrl),:,opt-1]
                d=(X-Y)*(-1 if name=='kl' else 1)
                lo1,lo,hi,hi1=np.quantile(W@d,[.025/6,.025,.975,1-.025/6])
                value=(d.mean()/Y.mean()) if name=='kl' and Y.mean()>0 else d.mean()
                row=dict(source=tag,step=opt,n=n,method='az8',control=ctrl,metric=name,trial=X.mean(),reference=Y.mean(),
                        gain=d.mean(),lo=lo,hi=hi,low_sim=lo1,high_sim=hi1,wins=int((d>0).sum()),losses=int((d<0).sum()))
                other.append(row)
                if ctrl=='raw8' and name in ('kl','string'):
                    threshold=.6 if name=='kl' else .10
                    tests.append({**row,'effect':value,'threshold':threshold,'passed':int(lo1>0 and value>=threshold)})
    if short:return
    for key,rows in [('distributions',summaries),('primary',tests),('paired',other),('intervals',audit)]:
        dump('results/bh-'+key+'.csv',rows)
def speed(folder=Path('data/telling')):
    rows=list(csv.DictReader(open(folder/'speed.csv')))
    assert len(rows)==7*9*2
    table=[]
    for b in (1,4):
        data=[r for r in rows if int(r['batch'])==b]
        def get(name):
            r=sorted([d for d in data if d['method']==name],key=lambda d:int(d['rep']))
            assert list(map(int,[v['rep'] for v in r]))==list(range(9))
            assert len({x['sequences'] for x in r})==1
            assert all(int(x['cache_bytes'])==int(x['k'])*2*2*b*3*112*128*4 for x in r)
            return r
        for name in sorted({r['method'] for r in data}):
            ours=get(name);full=get('native')
            for metric in ('prompt_ms','token_ms','end_ms'):
                arr=np.array([float(i[metric]) for i in ours]);ref=np.array([float(i[metric]) for i in full])
                v=ref/arr
                table.append(dict(batch=b,method=name,metric=metric,median=np.median(arr),min_ms=arr.min(),max_ms=arr.max(),
                           median_ratio=np.median(v),ratio_of_medians=np.median(ref)/np.median(arr),times=int((v>1).sum()),
                           count=len(v),cache_bytes=ours[0]['cache_bytes']))
    dump('results/bh-time.csv',table)
if __name__=='__main__':
    exact()
    if 'exact' in sys.argv:pass
    elif 'quick' in sys.argv:analyze(Path('reports/native/generate-quick'),True)
    else:analyze();speed()
