"""Independent static-baseline and exact temporal permutation analysis of archived KV streams."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from itertools import permutations
import csv
from scipy.optimize import linear_sum_assignment
from check_bo import static_floor
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reports/native'
KEYS=('round','exact','minus','one','nearest','minus_norm','minus_flip','minus_rand','norm','token','zero','flip','other','axis4','axis16','axis64','bos','patch','recurrent1','recurrent2')


def save(name,items):
    with (HERE/f'br-{name}.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def assets(tag,k,l):
    results={}
    for path in sorted((SOURCE/'axis-return').glob(f'{tag}-rebuild-*.npz')):
        with np.load(path,allow_pickle=False) as ff:
            for name,v,x in zip(ff['labels'],ff['kv'],ff['states']):
                assert name not in results and v.shape==(k*l,2,384)
                results[name]=v.reshape(k,l,2,384).astype('d'),x[0]
    with np.load(SOURCE/'axis'/f'{tag}-candidate.npz') as ff:
        bank=dict(zip(ff['labels'],ff['embeddings']))
        for key in ('one','zero','round','token','flip','other','norm','axis4','axis16','axis64'):
            assert np.array_equal(bank[key],results[key][1])
        assert np.array_equal(bank['avg'],results['exact'][1])
        assert np.array_equal(bank['round']-bank['one'],results['minus'][1])
        b=results['patch'][1]!=results['bos'][1]
        assert b.sum()==1 and np.array_equal(np.where(b,results['patch'][1],0.),results['nearest'][1])
    assert np.count_nonzero(results['zero'][0])==0 and set(KEYS)<=set(results)
    return {key:v for key,(v,_) in results.items()}


def diagnostic(t,v,perm):
    center,minimum,w=static_floor(t)
    weighted=lambda x,y:np.mean((x*y).sum(-1)*w)
    price=lambda x:weighted(x-t,x-t)
    k=len(t)
    assert np.isclose(minimum,price(center))
    def mean(z):return np.einsum('slv,slvd->lvd',w,z)/w.sum(0)[...,None]
    u=t-center;d=v-mean(v)
    vv=weighted(d,d);cross=weighted(u,d)
    gamma=max(0.,cross/vv) if vv>1.e-25 else 0.
    corr=cross/np.sqrt(minimum*vv) if vv>1.e-25 else 0.
    corrected=weighted(u-d,u-d)
    fit=weighted(u-gamma*d,u-gamma*d)
    assert np.isclose(fit,minimum*(1.-max(0.,corr)**2))
    assert np.isclose(fit,price(mean(t-gamma*v)+gamma*v))
    assert np.isclose(corrected,price(mean(t-v)+v))
    assert minimum<=1.+1.e-8 and minimum>1.e-12
    costs=np.empty((k,k))
    for j in range(k):
        costs[:,j]=(((v[j]-t)**2).sum(-1)*w).mean(axis=(1,2))
    ordered=price(v)
    all_prices=costs[np.arange(k),perm].mean(1)
    assert np.isclose(all_prices[0],ordered)
    best=int(np.argmin(all_prices));low=all_prices[best]
    a,b=linear_sum_assignment(costs)
    assert np.isclose(low,costs[a,b].mean())
    equal=1.e-8*(1.+ordered)
    previous=(all_prices<ordered-equal).sum()
    atmost=(all_prices<=ordered+equal).sum()
    near=costs.argmin(0)
    return dict(static=minimum,price=ordered,better=int(ordered<minimum-equal),
              static_fraction=1.-ordered/minimum,shifted=corrected,
              rel_gain_scale=gamma,dynamic_corr=corr,dynamic_share=1.-fit/minimum,
              best=low,best_perm='-'.join(map(str,perm[best]+1)),total=len(perm),
              strictly_better=int(previous),atmost=int(atmost),fraction=atmost/len(perm),
              nearest='-'.join(map(str,near+1)),nearest_hits=int(np.sum(near==np.arange(k)))),costs


def run(tag,k,l):
    z=assets(tag,k,l);data=[];pairs=[]
    perms=np.array(list(permutations(range(k))))
    s=list(csv.DictReader((SOURCE/'axis'/f'{tag}-signal.csv').open()))
    ref={row['key']:float(row['joint']) for row in s}
    closest=min((row for row in s if row['nonzero']=='1'),key=lambda row:float(row['joint']))
    for target in ('exact','round'):
        for name,obj in z.items():
            for kind,idx in [('both',slice(None)),('key',slice(0,1)),('value',slice(1,2))]:
                out,grid=diagnostic(z[target][:,:,idx],obj[:,:,idx],perms)
                base=dict(model=tag,target=target,method=name,signal=kind)
                data.append(dict(**base,**out))
                if target=='exact' and kind=='both':
                    key=closest['key'] if name=='nearest' else name
                    if key in ref:
                        assert np.isclose(out['price'],ref[key],atol=2.e-5,rtol=2.e-4),(name,out['price'],ref[key])
                    if name in KEYS:
                        print(tag,name,'static, actual, fitted shape share',
                            np.round([out['static'],out['price'],out['dynamic_share']],5).tolist(),
                            'optimal',out['best_perm'],'best count',out['atmost'],'nearest',out['nearest'],flush=True)
                for i in range(k):
                    for j in range(k):
                        pairs.append(dict(**base,teacher=i+1,candidate=j+1,loss=grid[i,j]))
    return data,pairs


if __name__=='__main__':
    a,b=run('muon',8,2);c,d=run('ouro',3,28)
    save('kv',a+c);save('times',b+d)
    print('rows',len(a+c),'distances',len(b+d),flush=True)
