"""BQ. Compare one dominant axis, its complement and higher energy approximations."""
import numpy as np
from pathlib import Path
import sys
from axis_audit import TAG,PLAN,FOLDER,validate,save,interval,N

EXPECT={
    'muon':[('one','raw',.50),('one','axis4',0.),('one','axis16',0.)],
    'ouro':[('raw','one',0.),('minus','raw',.70),('round','minus',0.)]
}

def compression(tag):
    with np.load(FOLDER/(tag+'-candidate.npz')) as x:v=x['q'];m=x['labels'].tolist();em=x['embeddings']
    v=v.astype(float)
    names=['one','axis4','axis16','zero','round']
    y={k:em[m.index(k)].astype(float) for k in names}
    y['minus']=y['round']-y['one']
    pos=np.abs(v).argmax()
    assert y['minus'][pos]==0 and np.array_equal(y['one']!=0,np.arange(len(v))==pos)
    out={}
    for k,q in y.items():
        mask=(q!=0)
        out[k]=dict(dimension=int(mask.sum()),norm=float(np.linalg.norm(q)),energy=float(v[mask]@v[mask]/(v@v)),
                    angle=float(np.arccos(np.clip(q@v/np.linalg.norm(q)/np.linalg.norm(v),-1.,1.))*180/np.pi) if mask.any() else '')
    return out

def sample(key,path,case,extra,nrep=N,test=False):
    with np.load(path) as a:
        x=a['score'].astype(float);names=a['methods'].tolist();dg=str(a['signature'])
    if not test:assert dg==PLAN[case]['inputs'][key]
    validate(names,x)
    result=[];diagnostic=[];tape=[]
    for skip in ([0] if test else [0,1]):
        p=x[:,skip:].mean(axis=2)
        n=p.shape[1];wt=np.random.default_rng(128054).multinomial(n,[1/n]*n,size=nrep)/n
        base=dict(model=key,source=case,removed=skip,documents=n,positions=n*x.shape[2],draws=nrep)
        r={k:v for k,v in zip(names,p)}
        a={k:np.vstack([v.mean(0),wt@v]) for k,v in r.items()}
        for k,attrs in extra.items():
            fraction=1-a[k][:,3]/a['raw'][:,3]
            diagnostic.append(dict(**base,method=k,**attrs,nll=a[k][0,0],accuracy=100*a[k][0,1],
                kl=a[k][0,3],fraction=fraction[0],lo=np.quantile(fraction[1:],.025),hi=np.quantile(fraction[1:],.975)))
        for better,worse,threshold in EXPECT[key]:
            improvement=a[worse]-a[better]
            gap=(1-threshold)*a[worse][:,3]-a[better][:,3]
            delta=r[worse][:,3]-r[better][:,3]
            row=dict(**base,preferred=better,over=worse,threshold=threshold,wins=int(np.sum(delta>0)),
                     clears=int(np.sum(delta>threshold*r[worse][:,3])),nll_gain=improvement[0,0],
                     acc_gain=-100*improvement[0,1],kl_gain=improvement[0,3],**interval(gap,18))
            result.append(row)
            if skip==0:print(key,case,better,worse,threshold,row['wins'],np.round([row['value'],row['simlo'],row['simhi']],5))
        for can in ('one','patch'):
            v=a[can];b=a['bos'];simple=a['raw']
            for field,off in [('kl',.5*simple[:,3]-v[:,3]),('nll',simple[:,0]-v[:,0]),
                        ('nll_given_bos',b[:,0]-v[:,0]),('acc_given_bos',100*(v[:,1]-b[:,1]))]:
                tape.append(dict(**base,candidate=can,goal=field,**interval(off,48)))
    return result,diagnostic,tape
def main(tag):
    out=[[],[],[]]
    extra=compression(tag)
    for task in ('imdb','xsum','bills'):
        for cap,line in zip(out,sample(tag,Path('data')/TAG[tag]/(task+'.npz'),task,extra)):cap.extend(line)
    for name,r in zip(('tests','compression','sensitivity'),out):save('bq-'+tag+'-'+name,r)
if __name__=='__main__':
    for tag in sys.argv[1:] or TAG:
        if tag=='--test':
            for key,expected in [('muon',.0051548),('ouro',.953103)]:
                q=compression(key)
                assert abs(q['one']['energy']-expected)<1.e-5 and abs(q['one']['energy']+q['minus']['energy']-1.)<1.e-12
            sample('muon',Path('cache/bp-control/imdb.npz'),'imdb',compression('muon'),100,True)
            print('input energy and audit code on development data verified')
        else:main(tag)
