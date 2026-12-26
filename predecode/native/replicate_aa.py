"""Recompute the original held-out one-position results from the per-token trace, NumPy only."""
from pathlib import Path
import numpy as np,csv,math,json
def stats(v):
    assert np.isfinite(v).all() and v.shape==(48,127,4)
    assert np.isin(v[:,:,:2],[0,1]).all() and v[:,:,2].min()>=0 and v[:,:,3].min()>-3e-5
    return v[:,4:].mean(1,dtype='d')*np.array([100.,100.,1.,1.])
def interval(a,idx):
    return np.quantile(a[idx].mean(1),[.025,.975],axis=0)
def save(file,rows):
    with open(file,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def analyze(base=Path('data/hstart')):
    meta=json.load(open(base/'manifest.json'))
    rows=list(csv.DictReader(open(base/'scores.csv')))
    pairs=[];summaries=[]
    draws=np.random.default_rng(916271).integers(48,size=(30000,48))
    for src in ['test_extra','news_extra']:
        used=set(i for ids in meta['input'][src[:-6]]['clusters'] for i in ids)
        assert len(meta['input'][src]['clusters'])==48
        for ids in meta['input'][src]['clusters']:
            keys=set(ids)
            assert keys and not used.intersection(keys)
            used.update(keys)
        with np.load(base/(src+'.npz')) as file:
            table={name:stats(file[name]) for name in file.files}
        for name,value in table.items():
            k,method=name.split('_',1)
            rec=[r for r in rows if r['split']==src and r['k']==k and r['method']==method and r['start']=='4' and r['end']=='127']
            assert len(rec)==1 and int(rec[0]['positions'])==5904
            vals=[float(rec[0][q]) for q in ['agree','accuracy','nll','kl']]
            mean=value.mean(0)
            np.testing.assert_allclose(vals,mean,atol=2.e-8)
            lo,hi=interval(value,draws)
            for i,metric in enumerate(['match','accuracy','nll','kl']):
                summaries.append(dict(src=src,name=name,metric=metric,mean=mean[i],lo=lo[i],hi=hi[i],count=5904))
        for k in (7,8,9):
            cur=table[f'{k}_hstart'];first=table[f'{k}_native']
            next_name=f'{k+1}_native'
            contrasts=[f'{k}_native',next_name]
            if k<9:contrasts+=[f'{k+1}_temp','10_native']
            for title in contrasts:
                v=(cur-table[title])*[1,1,-1,-1];lo,hi=interval(v,draws)
                for i,key in enumerate(['match','accuracy','nll','kl']):
                    win=int((v[:,i]>0).sum());ties=int((v[:,i]==0).sum());total=48-ties
                    prob=min(1.,2*sum(math.comb(total,j) for j in range(min(win,total-win)+1))/2**total)
                    r=dict(src=src,name=f'{k}_hstart',reference=title,metric=key,improvement=v[:,i].mean(),lo=lo[i],hi=hi[i],
                            wins=win,ties=ties,p_sign=prob)
                    pairs.append(r)
            lost=1-cur[:,3].mean()/first[:,3].mean()
            counts=(first[:,2]>cur[:,2]).sum()
            print(src,k,'KL reduction',round(100*lost,3),'accuracy',round(cur[:,1].mean(),4),
                  'NLL decrease',round((first[:,2]-cur[:,2]).mean(),5),'wins',counts)
    save('results/aa-independent.csv',summaries);save('results/aa-paired.csv',pairs)
    print('checks',len(summaries),len(pairs))
if __name__=='__main__':analyze()
