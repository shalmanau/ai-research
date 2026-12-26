"""Document bootstrap on fixed AT-News interventions. No fitting."""
import numpy as np, json, csv
from pathlib import Path
out=Path(__file__).resolve().parent
def summarize(d):
    assert d['axes'].tolist()==['kl','nll','agree','accuracy']
    labels=d['labels'].tolist()
    assert labels==['raw','AT','post','only_ffn','direction','length']
    assert d['stats'].shape==(2,6,16,43,4) and d['teacher'].shape==(16,43,4)
    indices=np.random.default_rng(731927).integers(0,16,size=(20_000,16))
    teacher=d['teacher'].astype('d').mean(1)
    print('teacher',*np.round(teacher.mean(0),6))
    records=[]
    for a,(beta,k) in enumerate(zip(d['beta'],d['k'])):
        X=np.concatenate([d['stats'][a].astype('d').mean(2),teacher[None]],0)
        mean=X.mean(1)
        draws=X[:,indices].mean(2)
        assert draws.shape==(7,20000,4)
        norm=mean[0,0]-mean[1,0]
        den=draws[0,:,0]-draws[1,:,0];valid=den>0
        print('k',k,'D',beta,'denominator',norm,'rejected',int((~valid).sum()),'of',len(den))
        ratios=(mean[0,0]-mean[:,0])/norm
        for i,name in enumerate(labels+['teacher']):
            kl,nll,agree,acc=mean[i]
            outrow=dict(k=k,beta=beta,method=name,kl=kl,nll=nll,agree=agree,accuracy=acc,
                        denominator=norm,rejected=int((~valid).sum()))
            def ci(key,stat,values):
                lo,hi=np.percentile(values,[2.5,97.5]) if len(values) else (np.nan,np.nan)
                outrow.update({key:stat,key+'_lo':lo,key+'_hi':hi})
            ci('recovered',ratios[i],(draws[0,valid,0]-draws[i,valid,0])/den[valid])
            for j,key in ((0,'kl_gain'),(1,'nll_gain'),(2,'agreement_gain'),(3,'accuracy_gain')):
                sign=1 if j<2 else -1
                ci(key,sign*(mean[0,j]-mean[i,j]),sign*(draws[0,:,j]-draws[i,:,j]))
            outrow['docs_kl_better']=int((X[i,:,0]<X[0,:,0]).sum())
            outrow['docs_nll_better']=int((X[i,:,1]<X[0,:,1]).sum())
            print(name,'KL %.5f NLL %.5f r %.4f [%.4f, %.4f] dNLL %.4f [%.4f, %.4f]'%(
                kl,nll,ratios[i],outrow['recovered_lo'],outrow['recovered_hi'],
                outrow['nll_gain'],outrow['nll_gain_lo'],outrow['nll_gain_hi']))
            records.append(outrow)
        print('direct path',norm>0 and ratios[2]>=.75 and ratios[3]<=.25,
               'angular',norm>0 and ratios[4]>=.90 and ratios[5]<=.10)
    return records
if __name__=='__main__':
    d=np.load(out/'at-news.npz',allow_pickle=False)
    assert str(d['input_sha'])==json.loads((out/'at-news-input.json').read_text())['input_sha']
    records=summarize(d)
    with (out/'at-news.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
