"""Recompute AF, AK+AM and AN from token traces. No PyTorch. Rows are resampled in pairs."""
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from replicate_aa import save
metric=('match','acc','nll','kl')
sgn=np.array([1.,1.,-1.,-1.])
def digest(a):
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def convert(x,shape):
    assert x.shape==tuple(shape)+(4,) and np.isfinite(x).all()
    assert np.isin(x[...,:2],[0.,1.]).all() and (x[...,2]>=0).all() and x[...,3].min()>-3e-5
    return x.mean(1,dtype='d')*[100.,100.,1.,1.]
def load_table(series,src):
    if series=='af':
        folder=Path('reports/native/noise24')
        dims=(24,123)
        items=[r for r in csv.DictReader(open(folder/'summary.csv')) if r['text']==src]
    else:
        folder=Path('data')/dict(am='slotsb',an='shiftb')[series]
        dims=(48,123 if series=='am' else 31)
        src+='_extra'
        items=list(csv.DictReader(open(folder/(src+'.csv'))))
        saved=json.load(open('data/hstart/manifest.json'))['input'][src]
        key=json.load(open(folder/'map.json'))[src]
        assert saved['ids_sha']==key['ids_sha']
        for k,r in [('rows','rows_sha'),('clusters','groups_sha')]:assert digest(saved[k])==key[r]
    scores={}
    with np.load(folder/(src+'.npz'),allow_pickle=False) as g:
        z=g['stats']
        assert len(z)==len(items)
        for k,(row,record) in enumerate(zip(z,items)):
            if series=='am':
                assert int(record['index'])==k
                names=tuple(g['keys'][k])
                assert (record['group'],record['method'])==names
            if series=='an':
                assert int(record['idx'])==k
                names=tuple(g['tags'][k])
                assert tuple(record[q] for q in ('p','k','alignment','slot'))==names
            name='-'.join(names) if series!='af' else record['method']
            assert name not in scores and int(record['blocks'])==dims[0]
            val=convert(row,dims)
            check=[float(record[a]) for a in ('agree','accuracy','nll','kl')]
            np.testing.assert_allclose(val.mean(0),check,atol=2e-8)
            scores[name]=val
    if series=='am':
        frozen=np.load('data/hstart/'+src+'.npz')
        for lab,entry in [('ref-full','10_native'),('ref-early','8_native'),('ref-leading','8_hstart')]:
            new=scores[lab].mean(0);old=convert(frozen[entry][:,4:],dims).mean(0)
            print('cross_run',src,lab,'max KL/NLL delta',np.max(abs((new-old)[2:])))
            assert np.max(abs((new-old)[2:]))<.001
    return scores,dims

def counts(n,seed=13651):
    rng=np.random.default_rng(seed)
    return rng.multinomial(n,[1/n]*n,size=30000).astype('d')/n
def bounds(d):
    return np.quantile(d,[.025,.975],axis=0)
def summary(src,names,draws,samples):
    out=[]
    for lab,x in names.items():
        means=x.mean(0)
        low,hi=bounds(draws@x)
        out.append(dict(src=src,method=lab,rows=len(x),positions=samples,**{key+suf:float(v[i]) for i,key in enumerate(metric) for suf,v in [('',means),('_lo',low),('_hi',hi)]}))
    return out
def effect(src,scores,draws,left,right):
    a=scores[left];b=scores[right]
    delta=(a-b)*sgn
    lo,hi=bounds(draws@delta)
    for i,name in enumerate(metric):
        yield dict(src=src,method=left,against=right,metric=name,improve=delta[:,i].mean(),lo=lo[i],hi=hi[i],
            better=int((delta[:,i]>0).sum()),ties=int((delta[:,i]==0).sum()),total=len(a))
def relative(src,scores,draws,base,target,ref,threshold=None):
    raw=scores[base][:,3];x=scores[target][:,3]
    y=scores[ref][:,3] if ref else np.zeros_like(raw)
    denom=raw-y
    assert (draws@denom).min()>1.e-7
    value=(raw-x).mean()/denom.mean()
    samples=(draws@(raw-x))/(draws@denom)
    low,high=bounds(samples)
    print(src,target,base,ref,'share',np.round([value,low,high],4))
    return dict(src=src,method=target,base=base,goal=ref or 'KL=0',share=value,lo=low,hi=high,
           criterion=threshold if threshold is not None else '',reached=int(value>=threshold) if threshold is not None else '')
def analyze(series):
    stats=[];effects=[];shares=[]
    for src in ('test','news'):
        scores,(n,L)=load_table(series,src)
        draws=counts(n)
        if series=='am':
            scores['random4-mean']=np.mean([scores[f'random4-{i}'] for i in range(10)],axis=0)
        stats+=summary(src,scores,draws,n*L)
        def pair(a,b):
            if a!=b:effects.extend(effect(src,scores,draws,a,b))
        def share(b,a,c=None,threshold=None):
            shares.append(relative(src,scores,draws,b,a,c,threshold))
        if series=='af':
            for key in ('full','raw','leading','analytical'):pair('noise24',key)
            for key in ('noise24','leading','analytical'):share('raw',key,None,.5 if key=='noise24' else None)
        elif series=='am':
            share('ref-early','actual-early4','switch-all',.5)
            share('ref-early','fixed-noise','actual-value',.8)
            for other in ('switch-all','switch-k','actual-value','actual-early4','random4-mean','ref-leading','fixed-noise','length-average','length-per-position'):
                share('ref-early',other)
            for key in scores:
                pair(key,'ref-early')
                if key.startswith(('switch-','actual-','random4-')):pair('actual-early4',key)
                if key.startswith(('fixed-','actual-','length-')):pair('fixed-noise',key)
        elif series=='an':
            for p,k in [(8,10),(10,8),(8,6),(6,10)]:
                name=f'{p}-{k}-'
                main=name+'repeat-active'
                share(name+'repeat-old',main,None,.25 if (p,k)==(8,10) else None)
                for other in scores:
                    if other.startswith(name) or other.startswith(str(p)+'-'+str(p)+'-') or other=='10-10-uniform-natural':
                        pair(main,other)
                    if other.startswith(name) and other.endswith('-active'):
                        pair(other,other[:-6]+'old')
                pair(main,f'{k}-{k}-uniform-active')
    unique={tuple(row[k] for k in ('src','method','against','metric')):row for row in effects}
    save('results/'+series+'-trace.csv',stats);save('results/'+series+'-paired.csv',list(unique.values()))
    save('results/'+series+'-shares.csv',shares)
    print('panel',series,'rows',len(stats),'paired',len(unique))
def smoke():
    rng=np.random.default_rng(43583)
    a=counts(48)
    assert np.max(np.abs(a.sum(1)-1))<1e-10
    scores={name:rng.uniform(.1,.8,(48,4))+j for j,name in enumerate(['full','best','base'])}
    assert len(summary('toy',scores,a,123*48))==3
    assert .35<relative('toy',scores,a,'base','best','full')['share']<.65
    y=list(effect('toy',scores,a,'best','base'))
    assert y[3]['better']==48 and y[1]['better']==0
    print('panel checks ok')
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='test':smoke()
        else:analyze(s)
