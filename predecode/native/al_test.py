"""Frozen AL across different loop depths. Independent NumPy/SciPy re-scoring."""
import sys,csv,math,itertools,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from replicate_aa import save

def readrows(p):
    with open(p) as f:return list(csv.DictReader(f))
def fetch(folder,n=6):
    table={}
    for file,items in itertools.groupby(readrows(folder/'summary.csv'),key=lambda x:x['piece']):
        assert Path(file).name==file
        with np.load(folder/file,allow_pickle=False) as g:data=g['stats'].astype('d')
        entries=list(items)
        assert data.shape==(len(entries),n,123,4)
        assert np.isfinite(data).all() and set(np.unique(data[...,:2]))<={0.,1.}
        assert data[...,2].min()>=0 and data[...,3].min()>-3e-5
        for r,v in zip(entries,data):
            k=int(r['k']);key=(r['method'],r['treatment'],k)
            assert int(r['positions'])==n*123 and int(r['sequences'])==n
            np.testing.assert_allclose(v.mean((0,1))*[100,100,1,1],[float(r[q]) for q in ('agree','accuracy','nll','kl')],atol=2e-8)
            assert key not in table
            table[key]=v
    return table

def ratio(a,b,idx):
    # Ratio of the sums of divergences, first averaging within a whole input.
    x,y=[i[:,:,3].mean(1) for i in [a,b]]
    mean=1-y.sum()/x.sum()
    draws=1-y[idx].sum(1)/x[idx].sum(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return mean,lo,hi,draws
def spearman(x,y):
    # Last dimension corresponds to checkpoints.
    a,b=(rankdata(v,axis=-1) for v in (x,y))
    a-=a.mean(-1,keepdims=True);b-=b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def exact(x,y):
    # Exact two-sided p under the artificial null of exchangeable ranks.
    # No assumption of exchangeability in the primary criterion.
    n=len(x);assert len(np.unique(x))==len(np.unique(y))==n
    ranks=np.arange(1-n,n,2)
    dot=round(float(spearman(x,y))*np.dot(ranks,ranks))
    import collections
    dp=[collections.Counter() for _ in range(1<<n)]
    dp[0][0]=1
    for A,d in enumerate(dp[:-1]):
        k=A.bit_count()
        for i,b in enumerate(ranks):
            if A>>i&1:continue
            val=ranks[k]*b
            q=dp[A|1<<i]
            for z,c in d.items():q[z+val]+=c
    d=dp[-1];assert sum(d.values())==math.factorial(n)
    return sum(c for z,c in d.items() if abs(z)>=abs(dot))/math.factorial(n)

def evaluate(folder=Path('data/ytext')):
    specs=readrows('results/first-forecast.csv')
    meta={r['model']:r for r in readrows('results/bends.csv')}
    main=[r for r in specs if r['group']=='main']
    assert len(specs)==20 and len(main)==10 and {r['model'] for r in specs}==set(meta)
    rng=np.random.default_rng(952731)
    idx=rng.integers(6,size=(30000,6))
    rec=[];scales=[];boot={};denoms=[]
    for spec in specs:
        tag=spec['model'];L=int(spec['depth'])
        tab=fetch(folder/tag)
        base=tab['ref','native',L]
        assert np.max(np.abs(base[:,:,3]))<2e-5 and (base[:,:,0]==1).all()
        w={k:spec[k] for k in ('model','group','depth','coda','s','strong')}
        w.update(full_acc=base[:,:,1].mean()*100,full_nll=base[:,:,2].mean())
        for amp in ('0.5','2.0'):
            a=tab['scale',amp,L]
            b=tab['second',amp,L]
            for loc,v in enumerate([a,b]):
                val=v[:,:,3].mean(1)
                lo,hi=np.quantile(val[idx].mean(1),[.025,.975])
                scales.append(dict(**w,amp=amp,position=loc,kl=val.mean(),lo=lo,hi=hi,
                    acc=v[:,:,1].mean()*100,nll=v[:,:,2].mean(),match=v[:,:,0].mean()*100,
                    angular_bend=meta[tag][{'0.5':'half','2.0':'twice'}[amp]],base_bend=meta[tag]['original'],
                    first_second_ratio=a[:,:,3].sum()/max(1.e-12,b[:,:,3].sum())))
        for delta in [1,2]:
            k=L-delta
            if ('pre',str(delta),k) not in tab:
                assert spec['group']=='ordinary' or k<=L//2
                continue
            raw=tab['ref','native',k];pre=tab['pre',str(delta),k]
            F,lo,hi,B=ratio(raw,pre,idx);boot[tag,delta]=B
            v=raw-pre;win=int((v[:,:,2]>0).sum());lost=int((v[:,:,2]<0).sum())
            block=v.mean(1)
            lower,upper=np.quantile(block[idx].mean(1),[.025,.975],axis=0)
            item=dict(**w,delta=delta,F=F,lo=lo,hi=hi,k=k,raw_kl=raw[:,:,3].mean(),pre_kl=pre[:,:,3].mean(),
                raw_nll=raw[:,:,2].mean(),pre_nll=pre[:,:,2].mean(),nll_drop=v[:,:,2].mean(),
                nll_lo=lower[2],nll_hi=upper[2],nll_win=win,nll_lose=lost,nll_tie=raw[:,:,2].size-win-lost,
                odds_win=win/lost if lost else np.inf,block_win=int((block[:,2]>0).sum()),
                raw_acc=100*raw[:,:,1].mean(),pre_acc=100*pre[:,:,1].mean(),gain=-100*v[:,:,1].mean(),
                gain_lo=-100*upper[1],gain_hi=-100*lower[1],raw_match=100*raw[:,:,0].mean(),pre_match=100*pre[:,:,0].mean())
            rec.append(item)
            if delta==1:print(tag,'S,F,KL raw,KL pre,ΔNLL,Δacc',*[round(float(item[t]),5) for t in ('s','F','raw_kl','pre_kl','nll_drop','gain')])
    summary=[]
    for d in [1,2]:
        A=sorted([x for x in rec if x['group']=='main' and x['delta']==d],key=lambda t:-float(t['s']))
        if d==1:assert len(A)==10
        X=np.array([float(i['s']) for i in A]);Y=np.array([i['F'] for i in A])
        C=np.array([int(i['coda']) for i in A]);D=np.array([int(i['depth']) for i in A])
        rho=spearman(X,Y)
        draws=spearman(X,np.stack([boot[x['model'],d] for x in A],-1))
        lo,hi=np.quantile(draws,[.025,.975])
        active=int((Y[:5]>0).sum())
        loo=[spearman(np.delete(X,i),np.delete(Y,i)) for i in range(len(X))]
        line=dict(delta=d,n=len(A),spearman=rho,same_blocks_lo=lo,same_blocks_hi=hi,exchangeable_p=exact(X,Y),
                  top5_positive=active,primary_pass=int(rho>=.7 and active>=4) if d==1 else '',
                  loo_min=min(loo),loo_max=max(loo),median_coda=np.median(Y[C>0]),median_without=np.median(Y[C==0]),
                  rho_neg_coda=spearman(-C,Y),rho_loops=spearman(D,Y),large_positive=((X>=30)&(Y>0)).sum(),
                  large_count=(X>=30).sum(),other_positive=((X<30)&(Y>0)).sum(),other_count=(X<30).sum())
        summary.append(line)
        print(line)
    save('results/al-by-model.csv',rec);save('results/al-positions.csv',scales);save('results/al-primary.csv',summary)
def test():
    import scipy.stats
    for n in range(4,8):
        x=np.arange(n);y=np.random.default_rng(n).permutation(n)
        assert abs(spearman(x,y)-scipy.stats.spearmanr(x,y).statistic)<1.e-12
        z=np.array(list(itertools.permutations(x)))
        truth=np.mean(np.abs(spearman(x,z))>=abs(spearman(x,y))-1.e-10)
        assert abs(exact(x,y)-truth)<1.e-9
    table=fetch(Path('reports/native/leegrid/lee'),n=1)
    a=table['ref','native',7];b=table['pre','1',7]
    print('AL validation on existing Lee pilot, 123 positions',ratio(a,b,np.zeros((2,1),'i'))[:3])
if __name__=='__main__':
    test() if 'test' in sys.argv else evaluate()
