"""Independent IFM3 audit: when is an extra pass beneficial, fixing the initialization of every token?"""
from pathlib import Path
import csv,numpy as np
ROOT=Path('data/ifmthree/ifm3_results')
def main():
    summary=[];trace=[]
    rows={(r['split'],r['method']):r for r in csv.DictReader(open(ROOT/'summary.csv'))}
    for split,n,T in [('books',24,507),('wiki',24,123),('news',36,59),('wiki_bos',12,123)]:
        with np.load(ROOT/(split+'.npz')) as file:
            tags=list(map(str,file['methods']));q=file['stats'].astype(float)
            assert q.shape==(len(tags),n,T,4) and np.isfinite(q).all()
            assert list(file['channels'])==['agree_full','next_correct','next_nll_nats','kl_full_to_candidate']
        assert np.isin(q[:,:,:,:2],[0.,1.]).all() and q[:,:,:,2:].min()>=-.00001
        x=dict(zip(tags,q))
        for method,r in x.items():
            val=rows[split,method]
            st=r.mean((0,1))*[100,100,1,1]
            assert np.max(abs(st-np.array([float(val[w]) for w in ['agree','accuracy','nll','kl']])))<.0001
        measures={'accuracy_pp':(1,100),'nll_nats':(2,-1)}
        rng=np.random.default_rng(62534)
        W=rng.multinomial(n,[1/n]*n,30000)/n
        for metric,(ix,mul) in measures.items():
            raw=(x['full4']-x['raw3'])[:,:,ix]*mul
            lead=(x['H2at4']-x['H2'])[:,:,ix]*mul
            vals=[raw,lead,raw-lead,(x['H2']-x['raw3'])[:,:,ix]*mul]
            for name,arr in zip(['raw4_minus_raw3','advanced4_minus_advanced3','interaction','advanced3_minus_raw3'],vals):
                p=arr.mean(1)
                lo,l,h,hi=np.quantile(W@p,[.025/24,.025,.975,1-.025/24])
                summary.append(dict(split=split,metric=metric,contrast=name,n=n,time=T,gain=p.mean(),pos=(p>0).sum(),neg=(p<0).sum(),
                    lo=l,hi=h,low24=lo,high24=hi))
            flip=((raw.mean(1)>0)&(lead.mean(1)<0))
            print(split,metric,'original / advanced / sign flip docs',round(raw.mean(),5),round(lead.mean(),5),int(flip.sum()),'of',n)
        if split=='books':
            for start in range(0,T,64):
                for method,arr in x.items():
                    z=arr[:,start:start+64].mean((0,1))
                    trace.append(dict(split=split,method=method,from_pos=start+4,to_pos=min(start+64,T)+3,
                        agree=100*z[0],acc=100*z[1],nll=z[2],kl=z[3]))
    for name,data in [('reversal',summary),('distance',trace)]:
        with open('results/ifm3-'+name+'.csv','w') as f:w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
if __name__=='__main__':main()
