"""Causal rank-only evaluation against each stochastic target recording, with grouped query resampling."""
from pathlib import Path
import math,json,csv,gzip,sys,itertools,heapq
from collections import Counter,defaultdict
import numpy as np
from guard.race_bound import F,mask
NODES=(1,2,4,8,16,32,64)
KEYS=('r','poisson','top','ind')
DEPTH=8
def save(name,rows):
    with open('results/'+name+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def read(path):
    data=json.loads(gzip.decompress(Path(path).read_bytes()))
    meta=data['meta'];records=data['records']
    assert meta['format']==1 and len(records)>0 and len(records)%4==0
    assert len({(r['domain'],r['index']) for r in records})==len(records)
    for i,r in enumerate(records):
        assert r['order']==meta['skip']+i//4
        assert r['n']>0 and (r['eos'] or r['n']==meta['limit'])
        assert all(len(r[s])==r['n'] for s in (*KEYS,'tv','cond','gls4'))
        assert all(1<=x<=y<=65 and (x==1)==(y==1) for x,y in zip(r['r'],r['poisson']))
    return meta,records,data['audit']
def samples(rows,n=5000,seed=859220):
    # Stratified paired bootstrap at the independent prompt level.
    rng=np.random.default_rng(seed)
    q=np.asarray([r['domain'] for r in rows])
    return np.concatenate([rng.choice(np.flatnonzero(q==d),size=(n,int((q==d).sum()))) for d in np.unique(q)],axis=1)
def ci(a):return tuple(float(x) for x in np.quantile(a,[.025,.975]))
def mean_diff(first,second,divisor,ix):
    diff=np.asarray(first)-np.asarray(second)
    return (diff.sum()/divisor.sum(),*ci(diff[ix].sum(1)/divisor[ix].sum(1)))
def reduction(first,second,ix):
    x=np.asarray(first);y=np.asarray(second)
    return (1-x.sum()/y.sum(),*ci(1-x[ix].sum(1)/y[ix].sum(1)))
def list_stats(rows):
    results=[]
    for group in ['all']+sorted(set(z['domain'] for z in rows)):
        rr=rows if group=='all' else [z for z in rows if z['domain']==group]
        ix=samples(rr);size=np.array([r['n'] for r in rr])
        tv=np.array(sum((z['tv'] for z in rr),[]))
        alpha=np.array(sum((z['cond'] for z in rr),[]))
        for k in NODES:
            summary=dict(group=group,n=len(rr),tokens=int(size.sum()),k=k,tv=float(tv.mean()),
              single_communication_ceiling=float(1-tv.mean()),theory_tv=float(np.mean((1-tv)*(1-(tv/(1+tv))**k))),
              poisson_conditional_estimate=float(np.mean(1-alpha**k)))
            wins={m:np.array([np.sum(np.asarray(r[m])<=k) for r in rr]) for m in KEYS}
            if k==4:wins['gls4']=np.array([sum(r['gls4']) for r in rr])
            for m in KEYS+('gls4',):
                if m in wins:
                    x=wins[m]
                    gain,lo,hi=mean_diff(wins['r'],x,size,ix)
                    summary.update({m+'_hits':int(x.sum()),m+'_rate':x.sum()/size.sum(),m+'_gain':gain,m+'_lo':lo,m+'_hi':hi})
                else:
                    summary.update({m+tail:'' for tail in ('_hits','_rate','_gain','_lo','_hi')})
            results.append(summary)
    return results

def fit(y):
    # All-start observed paths and an IID rank mass model. No evaluation prompts.
    freq=Counter();raw=Counter()
    for a in y:
        raw.update(a)
        for i in range(len(a)):
            for j in range(i,min(i+DEPTH,len(a))):
                if a[j]>64:break
                freq[a[i:j+1]]+=1
    common=sorted(freq,key=lambda w:(-freq[w],len(w),w))[:64]
    if len(common)<64:
        for i in range(1,65):
            if bytes([i]) not in freq:common.append(bytes([i]))
    total=sum(raw.values())+0.065
    rates=sorted([(j,(raw[j]+.001)/total) for j in range(1,65)],key=lambda p:(-p[1],p[0]))
    heap=[];taken=[]
    def add(x,i,weight):
        if i>=64 or len(x)>=DEPTH:return
        r,p=rates[i]
        path=x+bytes([r])
        heapq.heappush(heap,(-weight*p,len(path),path,weight,i))
    add(b'',0,1.)
    while len(taken)<64:
        z,n,path,st,j=heapq.heappop(heap)
        taken.append(path)
        add(path,0,-z);add(path[:-1],j+1,st)
    return {'iid':taken,'empirical':common[:64]}
def constant():
    fixed={}
    for s in ('1/10','1/4','1/3','1/2','3/4'):
        fixed['risk'+s]=[bytes(w) for w,_ in mask(64,F(s),DEPTH)]
    fixed['chain']=[bytes([1])*j for j in range(1,65)]
    return fixed
def steps(y,order):
    t=frozenset(order)
    lag=sum(len(w)>1 and w[1:] not in t for w in t)
    assert all(len(w)==1 or w[:-1] in t for w in t)
    n=len(y);i=0;calls=[]
    while i<n:
        j=i+1
        while j<n and y[i:j] in t:j+=1
        calls.extend([len(calls)+1 if not calls else calls[-1]+1]*(j-i))
        i=j
    return calls,lag
def tree_stats(rows):
    ix=samples(rows)
    series=defaultdict(list);profile=[]
    fixed=constant()
    for m in KEYS:
        for fold in sorted({z['order']%8 for z in rows}):
            training=[bytes(z[m]) for z in rows if z['order']%8!=fold]
            if not training:raise ValueError('need at least two folds')
            methods=dict(fixed,**fit(training))
            for i,z in enumerate(rows):
                if z['order']%8!=fold:continue
                tape=bytes(z[m])
                for name,words in methods.items():
                    prev=None
                    for k in NODES:
                        seq,lag=steps(tape,words[:k])
                        gap=max(a-b for a,b in zip(seq,prev)) if prev else 0
                        if name.startswith('risk') or name in ('chain','empirical'):
                            assert lag==0 and gap<=0
                        prev=seq
                        series[(k,name,m)].append((i,seq[-1],lag,gap))
                        if k==8:
                            profile.append(dict(group=z['domain'],index=z['index'],order=z['order'],fold=fold,
                              n=z['n'],strategy=m,shape=name,k=k,calls=seq[-1],lag=lag,gap=gap,depth=max(map(len,words[:k]))))
    results=[]
    def values(k,name,m):
        x=sorted(series[k,name,m])
        assert len(x)==len(rows)
        return np.array([a[1] for a in x])
    for (k,name,m),z in sorted(series.items()):
        r=values(k,name,m);ref=values(k,name,'r')
        b=values(k,'risk1/3','r')
        gain,lo,hi=reduction(ref,r,ix)
        benefit,l,h=reduction(b,r,ix)
        results.append(dict(k=k,shape=name,strategy=m,n=len(r),calls=int(r.sum()),tokens=sum(y['n'] for y in rows),
           mean_per_call=sum(y['n'] for y in rows)/int(r.sum()),lag_cases=sum(a[2]>0 for a in z),
           losses_after_expanding=sum(a[3]>0 for a in z),
           replacing_with_shared_gain=gain,shared_lo=lo,shared_hi=hi,
           replacing_with_primary_gain=benefit,main_lo=l,main_hi=h,
           primary_worse=int(np.sum(b>r)),primary_better=int(np.sum(b<r))))
        if m=='poisson' and name.startswith('risk'):
            # Both masks contain all suffixes and all rank-wise predecessors.
            assert np.all(ref<=r)
    return results,profile
def analyze(path,name=None):
    meta,rows,checks=read(path)
    name=name or 'ck-'+meta['pair']
    print(name,len(rows),'of',meta['rows'],'tokens',sum(x['n'] for x in rows),'audits',len(checks),
          'mismatch',sum(not c['exact_token'] for c in checks),sum(not c['exact_rank'] for c in checks),
          'maximum differences',max(x['pmaxerr'] for x in checks),max(x['qmaxerr'] for x in checks))
    a=list_stats(rows)
    save(name+'-lists',a)
    for r in a:
        if r['group']=='all':
            print('k',r['k'],'tv',round(r['tv'],3),{s:r[s+'_hits'] for s in KEYS+('gls4',)},'delta pp',
                round(r['poisson_gain']*100,3),[round(r[f'poisson_{s}']*100,3) for s in ('lo','hi')])
    b,c=tree_stats(rows)
    save(name+'-trees',b);save(name+'-requests',c)
    for r in b:
        if r['k']==8 and (r['shape']=='risk1/3' or r['strategy']=='r'):
            print('8',r['shape'],r['strategy'],r['calls'],'tokens/call',round(r['mean_per_call'],3),'vs primary',
                  [round(100*r[s],3) for s in ('replacing_with_primary_gain','main_lo','main_hi')],flush=True)
if __name__=='__main__':analyze(*sys.argv[1:])
