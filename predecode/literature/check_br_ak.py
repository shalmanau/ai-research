"""Independent BR temporal trace transfer using saved AK noise-only sensitivities."""
from check_br_static import assets,SOURCE,HERE,save
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import csv,sys,json

SET=('round','minus','one','nearest','patch','bos','token','norm','flip','other','axis4','axis16')
BASELINE=['ak','ak4','direction','all_error','late_error','value_error','key_error','ak_target']


def compute():
    records=assets('muon',8,2)
    with np.load(SOURCE/'code'/'profiles.npz') as f: bank=f['balanced-7'].astype('d').reshape(7,2,2,3,128)
    with np.load(SOURCE/'switch'/'noise-8.npz') as f:
        assert int(f['start'])==3 and int(f['k'])==8 and f['u'].size==24
        direction=f['change'].astype('d')
        importance=f['integrated'].astype('d')
        delta=float(f['base']-f['full'])
        assert not np.any(direction==0.) and np.max(abs(direction-(bank[2:]-bank[:-2])))<1.e-6
        assert np.isclose(importance.sum(),delta,rtol=1.e-5)
    # The sensitivity was integrated along an existing path. It is not assumed to be the gradient at v.
    weight=importance/direction
    order=np.argsort(-importance.sum(-1).ravel(),kind='stable')
    first=np.zeros((len(order),1));first[order[:4]]=1.
    major=first.reshape(5,2,2,3,1)
    assert major[:,:,1].sum()==4
    m=bank[:-2]
    h=records['exact']
    results=[]
    for name,obj in records.items():
        assert obj.shape==(8,2,2,384)
        v=obj[3:].reshape(m.shape)
        estimates={}
        change=v-m
        for key,g in [('ak',weight),('direction',direction),('ak4',major*weight)]:
            numerator=(change*g).sum()
            denom=(direction*g).sum()
            estimates[key]=numerator/denom
        dist=((obj-h)**2).sum(-1)/np.maximum(1.e-8,(h*h).sum(-1))
        estimates.update(all_error=-dist.mean(),late_error=-dist[3:].mean(),key_error=-dist[3:,:,0].mean(),
                         value_error=-dist[3:,:,1].mean(),ak_target=-abs(1.-estimates['ak']))
        estimates.update({f't{i+4}':val for i,val in enumerate((change*weight).sum((1,2,3,4))/importance.sum())})
        results.append(dict(method=name,**estimates))
    save('ak',results)
    return {r['method']:r for r in results}


def rho(x,y):
    # y is [repeats,methods]; return Spearman correlation for each column of x.
    def normalize(v):
        q=rankdata(v,axis=1);q-=q.mean(1,keepdims=True)
        return q/np.linalg.norm(q,axis=1,keepdims=True)
    return normalize(y)@normalize(x).T


def compare(values,source):
    out=[]
    for name,omit in [('all',()),('no_nearest',('nearest',)),('short',('nearest','flip','other'))]:
        if source is None:
            rows=csv.DictReader((SOURCE/'axis'/'muon-pilot.csv').open())
            obs={r['key'].removeprefix('prepend-'):float(r['kl']) for r in rows if r['key'].startswith('prepend-')}
            labels=[k for k in SET if k in obs and k not in omit]
            ys=np.array([[-obs[k] for k in labels]])
            trials=[('pilot',ys)]
        else:
            labels=[k for k in SET if k not in omit]
            trials=[]
            for key in ('imdb','bills','xsum'):
                with np.load(source/(key+'.npz')) as ff:
                    sha=json.loads((SOURCE/'axis'/'inputs.json').read_text())[key]['inputs']['muon']
                    assert str(ff['signature'])==sha
                    all_labels=ff['methods'].tolist()
                    kl=ff['score'][[all_labels.index(k) for k in labels],...,-1].astype(float)
                    assert kl.shape==(len(labels),48,91)
                samples=np.random.default_rng(108365).multinomial(48,np.full(48,1/48),size=20000)/48.
                totals=-kl.mean(2).T
                ys=np.vstack((totals.mean(0),samples@totals))
                trials.append((key,ys))
        x=np.array([[values[k][q] for k in labels] for q in BASELINE])
        for key,ys in trials:
            score=rho(x,ys)
            gap=score[:,0]-score[:,BASELINE.index('all_error')]
            table=np.column_stack((score,gap))
            print(name,key,len(labels),dict(zip(BASELINE+['delta'],np.round(table[0],3).tolist())),flush=True)
            for i,method in enumerate(BASELINE+['delta']):
                if source is not None:
                    a,b=np.quantile(table[1:,i],[.025,.975])
                else:a=b=''
                out.append(dict(set=name,data=key,n=len(labels),predictor=method,correlation=table[0,i],lo=a,hi=b))
    save('ak-'+('pilot' if source is None else 'heldout'),out)


if __name__=='__main__':
    data=compute()
    for label in SET:print(label,{k:round(data[label][k],4) for k in BASELINE},flush=True)
    compare(data,None)
    if len(sys.argv)>1:compare(data,Path(sys.argv[1]))
