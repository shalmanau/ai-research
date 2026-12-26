"""Audit the cross-over and its causal contrasts from token-level teacher-forced scores."""
from pathlib import Path
import numpy as np,json,csv,sys
def contrasts(x):
    def o(a,b,r,s,beta=0,d=0):
        return x[f'F{a}{b}R{r}{s}D{d}B{beta}']
    y={}
    for q in (0,2):
        a,b=o(0,0,q,q),o(2,2,q,q)
        k,v=o(2,0,q,q),o(0,2,q,q)
        y[f'direct-R{q}']=a-b
        y[f'key-R{q}']=a-k
        y[f'value-R{q}']=a-v
        y[f'key.Sh-R{q}']=.5*(a-k+v-b)
        y[f'value.Sh-R{q}']=.5*(a-v+k-b)
        assert np.allclose(y[f'direct-R{q}'],y[f'key.Sh-R{q}']+y[f'value.Sh-R{q}'])
        y[f'nonadd-R{q}']=k+v-a-b
        y[f'only-rest-key-F{q}']=o(q,q,0,0)-o(q,q,2,0)
        y[f'only-rest-value-F{q}']=o(q,q,0,0)-o(q,q,0,2)
        y[f'pulse-R{q}']=a-o(0,0,q,q,beta=3)
        y[f'negative-R{q}']=a-o(0,0,q,q,beta=-3)
        for j in (1,2,3):
            y[f'delay{j}-F{q}']=o(q,q,2,2)-o(q,q,2,2,d=j)
    y['total']=o(0,0,0,0)-x['live']
    y['via-rest']=o(2,2,0,0)-x['live']
    for k in ('direct','key','value','key.Sh','value.Sh','nonadd','pulse','negative'):
        y[k+'-interaction']=y[k+'-R0']-y[k+'-R2']
    return y
def store(rows,path):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def calculate(folder='data/lockone',smoke=False):
    ours=[];paired=[];checked=[]
    setup=json.load(open(str(folder)+'/sources.json'))
    assert len(set(q[0] for q in setup['book_offsets']))==24
    assert not set(setup['excluded'])&set(q[0] for q in setup['book_offsets'])
    for idx,tag in enumerate(['test'] if smoke else ['book','test','news']):
        a=np.load(Path(folder)/(tag+'.npz'))
        names=list(a['methods']);s=a['stats'].astype('d')
        assert len(set(names))==len(names)==29
        n=1 if smoke else 24 if tag=='book' else 48
        assert s.shape==(29,n,6 if smoke else 95,4) and np.isfinite(s).all()
        assert np.isin(s[...,:2],[0.,1.]).all() and (s[...,2]>=0).all() and (s[...,3]>=-.0001).all()
        assert np.min(s[0,:,:,0])==1 and np.max(np.abs(s[0,:,:,3]))<1.e-5
        raw=dict(zip(names,s))
        if tag!='book' and not smoke:
            before=np.load(f'data/prefix/{tag}_extra.npz')
            prev=json.load(open('data/prefix/manifest.json'))['input'][tag+'_extra']
            assert setup[tag]==prev['ids_sha']
            for na,early in [('F00R00D0B0','8_p0'),('F00R22D0B0','8_rest'),('F22R22D0B0','8_late'),('live','8_p1'),('full','10_teacher')]:
                diff=raw[na]-before[early][:,32:127].astype('d')
                z=np.max(abs(diff[:,:,2:]),axis=(0,1))
                st=abs(diff[:,:,2:]).mean((0,1))
                checked.append(dict(tag=tag,variant=early,n=n*95,disagree=int(abs(diff[:,:,0]).sum()),label=int(abs(diff[:,:,1]).sum()),
                       mean_nll=st[0],mean_kl=st[1],max_nll=z[0],max_kl=z[1]))
                assert st.max()<.001 and z.max()<.3
        x={k:v.mean(1) for k,v in raw.items()}
        for name,val in x.items():
            a,b,c,d=val.mean(0)
            ours.append(dict(domain=tag,n=n,method=name,agreement=100*a,accuracy=100*b,nll=c,kl=d))
        gains=contrasts({k:v*np.array([-100.,-100.,1.,1.]) for k,v in x.items()})
        rng=np.random.default_rng(814733+idx)
        B=100000 if not smoke else 127
        counts=rng.multinomial(n,[1/n]*n,size=B).astype('d')/n
        for key,z in gains.items():
            s=counts@z
            levels=np.quantile(s,[.025/9,.025,.975,1-.025/9],axis=0)
            for i,metric in enumerate(['agree','accuracy','nll','kl']):
                treatment=metric=='nll' and key in ('direct-R0','direct-R2','direct-interaction')
                gain=z[:,i]
                entry=dict(domain=tag,groups=n,contrast=key,metric=metric,primary=int(treatment),
                           mean=gain.mean(),low_sim=levels[0,i],low=levels[1,i],high=levels[2,i],
                           high_sim=levels[3,i],positive=int((gain>0).sum()),negative=int((gain<0).sum()))
                paired.append(entry)
                if treatment:print(tag,key,np.round([entry[k] for k in ('mean','low_sim','high_sim')],5),entry['positive'],n)
    if not smoke:
        for name,rows in [('methods',ours),('gains',paired),('recheck',checked)]:store(rows,f'results/au-{name}.csv')
    print('audited',len(ours),len(paired),len(checked))
if __name__=='__main__':calculate('reports/native/lock-smoke',True) if 'smoke' in sys.argv else calculate()
