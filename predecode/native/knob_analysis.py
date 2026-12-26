"""Recompute paired NLL / KL criteria. Treatment selection does not use any evaluation rows."""
from pathlib import Path
import numpy as np,csv,sys,json
def save(rows,path):
    with open(path,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def read(folder,tag,quick):
    n=1 if quick else 32 if tag=='book' else 48
    with np.load(folder/(tag+'.npz')) as z:
        keys=list(map(str,z['methods']));q=z['stats'].astype('d')
    truth=json.load(open('reports/native/dose/sources.json'))
    assert json.load((folder/(tag+'.json')).open())['ids']==truth[tag]
    assert len(set(keys))==len(keys)
    assert q.shape==(len(keys),n,5 if quick else 123,4)
    assert np.isin(q[...,:2],[0.,1.]).all() and (q[...,2:]>=-.0001).all() and np.isfinite(q).all()
    scores=dict(zip(keys,q))
    full=scores['raw@10']
    assert np.all(full[...,0]==1.) and np.abs(full[...,3]).max()<.0001
    if not quick and (Path('data/pulse')/(tag+'.npz')).exists():
        with np.load(Path('data/pulse')/(tag+'.npz')) as p:
            a=p['stats']
            items=[str(x) for x in p['keys']]
            for left,right in [('pulse@8','3@8'),('head@8','advance@8'),('raw@8','0@8'),('raw@10','0@10')]:
                if right not in items:continue
                dst=a[items.index(right),...,:4].astype('d')
                err=abs(scores[left]-dst).mean((0,1))
                print('AT overlap',tag,right,err,flush=True)
                assert err.max()<.002
    x={k:v.mean(1)*np.array([100,100,1,1]) for k,v in scores.items()}
    return x,n,q.shape[2]
def pairs(x):
    for k in x:
        arm,depth=k.split('@')
        if arm=='raw':continue
        yield k,'raw@'+depth
        if depth=='8' and arm not in ('head','pulse') and '-' not in arm:
            yield k,'head@8'
            yield k,'pulse@8'
    for k in ('solo','dial8','noise','dial12','az'):
        yield k+'@8',k+'@10'
        yield k+'@12',k+'@10'
    yield 'az@8','az-mirror@8'
    for z in [8,12]:
        yield f'dial{z}@{z}',f'dial{20-z}@{z}'
    for a in ('solo','dial8','az'):
        for name in ('first','other','left','right','previous','following',*(f'random{i}' for i in range(5))):
            yield a+'@8',a+'-'+name+'@8'
def run(base='data/knobtwo',quick=False,B=100000):
    folder=Path(base)
    rules=json.load((folder/'plan.json').open())
    choices=json.load(open('reports/native/knob/choice.json'))
    assert rules['solo']==choices['single']
    for k in (7,8,9,11,12):assert rules['dial'+str(k)]==choices['dual'][str(k)]
    noise=json.load(open('reports/native/knob/noise-choice.json'))
    assert all(noise[k]==v for k,v in rules['noise'].items())
    assert len({(rules['dial'+str(k)]['matrix'],rules['dial'+str(k)]['row'],rules['dial'+str(k)]['col'])
              for k in (7,8,9,11,12)})==1
    mean=[];paired=[];portions=[];display=[];best=[]
    for num,tag in enumerate(['test'] if quick else ('test','news','book')):
        x,n,nt=read(folder,tag,quick)
        rng=np.random.default_rng(2163728+num)
        weights=rng.multinomial(n,[1/n]*n,B).astype('d')/n
        factors=np.array([1.,1.,-1.,-1.])
        levels=[.025/18,.025,.975,1-.025/18]
        for k,r in x.items():
            a,b,c,d=r.mean(0)
            mean.append(dict(text=tag,method=k,sequences=n,tokens=n*nt,agreement=a,accuracy=b,nll=c,kl=d,ppl=np.exp(c)))
        for treatment,control in pairs(x):
            z=(x[treatment]-x[control])*factors
            m=z.mean(0);q=np.quantile(weights@z,levels,axis=0)
            for i,metric in enumerate(['agreement','accuracy','nll','kl']):
                main=control=='raw@8' and treatment in ('solo@8','noise@8','dial8@8') and i in (2,3)
                paired.append(dict(text=tag,n=n,metric=metric,method=treatment,control=control,gain=m[i],
                     low=q[1,i],high=q[2,i],low_sim=q[0,i],high_sim=q[3,i],
                     wins=int((z[:,i]>0).sum()),losses=int((z[:,i]<0).sum()),primary=int(main)))
            if control=='raw@8' and ('-' not in treatment or treatment.startswith('ax-')):
                diff=z[:,3];v=x[control][:,3]
                ci=np.quantile((weights@diff)/(weights@v),levels)
                share=diff.mean()/v.mean()
                portions.append(dict(domain=tag,method=treatment,ratio=share,low=ci[1],high=ci[2],low_sim=ci[0],
                    high_sim=ci[3],gain_nll=m[2],gain_acc=m[1],pass_target=int(share>=.5 and m[2]>0),
                    pass_adjusted=int(share>=.5 and min(q[0,2:])>0)))
                print(tag,treatment,np.round([share,m[2],m[1],ci[0]],5))
        for arm in ('solo','dial8','az'):
            j,k,a,b=[x[p+'@8'] for p in ['raw',arm,arm+'-first',arm+'-other']]
            raw=(k-j)*factors;first=(a-j)*factors;other=(b-j)*factors
            diff=raw-first-other
            for i,measure in enumerate(['agree','acc','nll','kl']):
                l,h=np.quantile(weights@diff[:,i],[.025,.975])
                display.append(dict(domain=tag,method=arm,metric=measure,total=raw[:,i].mean(),first=first[:,i].mean(),
                                other=other[:,i].mean(),interaction=diff[:,i].mean(),low=l,high=h))
        for name in ('raw','solo','dial8','dial12','noise','az'):
            v=np.stack([x[name+'@'+str(k)] for k in range(7,13)],1)
            meanv=v.mean(0)
            where=np.argmin(meanv,axis=0)
            best.append(dict(domain=tag,weight=name,best_nll=7+where[2],best_kl=7+where[3],best_agreement=7+np.argmax(meanv[:,0]),
                             kl_at_8=meanv[1,3],kl_at_10=meanv[3,3],kl_at_12=meanv[5,3]))
    assert sum(x['primary'] for x in paired)==(6 if quick else 18)
    print('audited',len(mean),len(paired),len(best))
    if not quick:
        for key,data in [('out',mean),('effects',paired),('fraction',portions),('path',display),('optima',best)]:save(data,f'results/aw-{key}.csv')
if __name__=='__main__':run('reports/native/knob-smoke',True,123) if 'smoke' in sys.argv else run()
