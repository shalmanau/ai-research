"""Price every suffix. Estimate policies by question (no test labels at decision time)."""
import argparse,json,math,gzip,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.stats import rankdata

def read(folders):
    rows=[]; seen=set()
    for folder in folders:
        for path in sorted(Path(folder).glob('bt-*.json.gz')):
            p=json.loads(gzip.decompress(path.read_bytes()))
            md=p['metadata']
            assert md.get('suffix_cache_version',0)>=3, 'v1/v2 technical trials excluded (cache or answer pricing)'
            assert len(p['records'])+md['padding']==md['batch']
            for row in p['records']:
                key=(row['domain'],row['split'],row['id'])
                assert key not in seen
                seen.add(key)
                prev=None
                for c in md['caps']:
                    r=row['trace'][str(c)]
                    assert r['used']<=c and r['hit'] in (0,1)
                    if prev and prev['ended']:
                        assert (r['used'],r['path'])==(prev['used'],prev['path'])
                        if prev['answer']!=r['answer']:
                            raise ValueError('inconsistent finished answers')
                    prev=r
                    assert r['branches']['plain']['log']==r['branches']['r4']['log']
                    assert np.isfinite(r['branches']['plain']['log']).all()
                rows.append(dict(row,model=md['tag'],dtype=md['dtype']))
    assert len({r['model'] for r in rows})==1
    return sorted(rows,key=lambda x:(x['domain'],x['split'],x['rank']))

def vector(p):
    z=np.array(p['log'],dtype=float,copy=True)
    z-=logsumexp(z)
    return z
def entropy(z):return float(-z@np.exp(z))
def sig(z,i):
    return float(z[i]-logsumexp(np.delete(z,i)))
def contrast(z,o):
    i,j=np.argsort(-z)[:2]
    u,v=z-o,np.exp(z)
    return [float(z.argmax()!=o.argmax()),sig(o,i)-sig(z,i),float(o[i]-o[j]-(z[i]-z[j])),
            entropy(o)-entropy(z),float(abs(v-np.exp(o)).sum()*.5),float(v@u),
            float(np.max(np.delete(o-z,i))),float(o.max())]
def features(r):
    # No field taken from the continuation after the decision point.
    item=r['trace']['48'];h=item['branches'];p=h['plain']
    z=vector(p);a,b=np.sort(z)[-2:]
    base=[float(r['domain']=='arc'),r['length'],entropy(z),b,b-a,p['summary'][0],p['summary'][4],
          p['summary'][6],float(item['format']),item['cost']]
    exitf=base+item['gate']
    for k in ('r2','r3'):exitf+=contrast(z,vector(h[k]))
    imag=vector({'log':2*z-vector(h['r3'])})
    v={'uncertain':base,'native':exitf,'project':exitf+contrast(z,imag),
       'entropy':[entropy(z)],'margin':[float(1./(1+b-a))],
       'drift':[contrast(z,vector(h['r3']))[5]]}
    for k in ('shift','mirror','other','key','value','challenge','steer'):
        if k not in h:continue
        d=contrast(z,vector(h[k]))
        v[k]=exitf+d
        if k=='shift':v['unsigned']=exitf+[d[0],d[4],d[5]]
    if 'challenge' in h:v['pair']=exitf+contrast(vector(h['neutral']),vector(h['challenge']))
    return v

def flop(r,previous,length,heads):
    # Dense MAC times two, accounts for causal triangular QK and AV arithmetic.
    # Excludes elementwise ops; no equivalence between FLOPs and latency assumed.
    H=2048;V=49152;I=5632;L={'14':24,'26':48}[r['model']]
    matrix=2*(4*H*H+3*I*H)
    attend=4*H*(previous+(length+1)*.5)
    return (length*4*L*(matrix+attend)+heads*2*H*V)/1.e12
def bill(r,cap,method=None):
    """Ideally unpadded dense TFLOP count. Execution timings in raw files separately."""
    t=r['trace'][str(cap)]
    length=r['length'];used=t['used']
    p=length+used
    c=flop(r,0,p,used+1)
    # Price the four projections of the actual trial even at final answer.
    c+=flop(r,p,7+t['cost']-1,4+t['cost']-1)
    if method and not r['trace']['48']['ended']:
        if cap>48:
            h=r['trace']['48']
            c+=flop(r,length+48,7+h['cost']-1,4+h['cost']-1)
        if method not in ('native','uncertain','project','entropy','margin','drift'):
            for z in {'challenge':[24],'pair':[21,24]}.get(method,[7]):
                c+=flop(r,length+48,z,4)
    return c
def table(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def auc(d,score):
    y=d>0
    if y.all() or not y.any():return np.nan
    a=y.sum()
    return float((rankdata(score)[y].sum()-a*(a+1)*.5)/(a*(len(y)-a)))
def reg(x,y,x1):
    avg=x.mean(0);sd=x.std(0)
    sd[sd<1.e-7]=1.
    z=((x-avg)/sd).clip(-5.,5.)
    w=np.linalg.solve(z.T@z+np.eye(x.shape[1])*(len(y)*.25),z.T@(y-y.mean()))
    return y.mean()+((x1-avg)/sd).clip(-5.,5.)@w
def choose(score,cost1,cost2,budget):
    # Calibration uses fit examples only. A deployment never sees the cost or score of a later answer.
    ix=np.argsort(-score,kind='stable')
    delta=cost2-cost1
    n=int(((np.cumsum(delta[ix])+cost1.sum())<=budget.sum()).sum())
    if not n:return np.inf
    if n==len(ix):return -np.inf
    return float((score[ix[n-1]]+score[ix[n]])*.5)

def report(rows,dest):
    """Preregistered exploratory four-fold rule, separate calibration for each domain."""
    r=rows
    d=np.array([i['domain'] for i in r])
    assert len(set(np.unique(d,return_counts=True)[1]))==1, 'balanced pilot only, report held-out data by domain'
    folds=np.array([int(i['sha'][:8],16)%4 for i in r])
    active=np.array([not i['trace']['48']['ended'] for i in r])
    fx=[features(i) for i in r]
    truth=lambda cap:np.array([i['trace'][str(cap)]['hit'] for i in r],int)
    early,mid,late=map(truth,(48,120,192))
    delta=late-early
    cost=lambda c,mode=None:np.array([bill(i,c,mode) for i in r])
    target=cost(120)
    choices={k:dict(hit=truth(int(k)),price=cost(int(k)),score=None,go=(active if k=='192' else np.zeros(len(r),bool))) for k in ('48','120','192')}
    choices['oracle']=dict(hit=np.maximum(late,early),price=np.where(delta>0,cost(192),cost(48)),score=None,go=delta>0)
    for k in fx[0]:
        x=np.array([f[k] for f in fx])
        c1,c2=cost(48,k),cost(192,k)
        assert np.all(c2>=c1-1.e-6)
        score=np.zeros(len(r));go=np.zeros(len(r),bool)
        for j in range(4):
            train=(folds!=j)&active;valid=(folds==j)&active
            assert np.sum(train)>4
            if not np.any(valid):continue
            s=x[:,0] if k in ("entropy","margin","drift") else reg(x[train],delta[train],x)
            score[valid]=s[valid]
            for domain in np.unique(d):
                fit=train&(d==domain)
                test=valid&(d==domain)
                if not np.any(test):continue
                threshold=max(0.,choose(s[fit],c1[fit],c2[fit],target[fit]))
                go[test]=s[test]>threshold
        choices[k]=dict(hit=np.where(go,late,early),price=np.where(go,c2,c1),score=score,go=go)
    result=[];individ=[];switches=[]
    for group in list(np.unique(d))+['all']:
        pick=(d==group) if group!='all' else np.ones(len(d),bool)
        mask=pick&(delta!=0)
        use=pick&active
        klist=list(choices)
        print(group, 'n',pick.sum(),'active',use.sum(),'repairs',(delta[pick]>0).sum(),'loss',(delta[pick]<0).sum())
        if group!='all':
            for cap in (48,120,192):
                records=[z['trace'][str(cap)] for z in r if z['domain']==group]
                hit=sum(z['hit'] for z in records)
                valid=sum(z['format'] for z in records)
                if group=='arc':
                    print('raw argmax',cap,sum(z['tokenhit'] for z in records),'of',len(records))
                print('limit',cap,'hits',hit,'format',valid,'of',len(records),'average length',round(np.mean([z['used'] for z in records]),2))
        for k in klist:
            p=choices[k];h=p['hit'];sc=p['score']
            y=dict(domain=group,method=k,n=int(pick.sum()),accuracy=100*h[pick].mean(),tflop=p['price'][pick].mean(),
                 relative=p['price'][pick].sum()/target[pick].sum(),vs120=100*(h-mid)[pick].mean(),vsnative=100*(h-choices['native']['hit'])[pick].mean(),
                 go=int((p['go']&pick).sum()),rescued=int(((h>early)&pick).sum()),lost=int(((h<early)&pick).sum()),
                 auc_delta=auc(delta[mask],sc[mask]) if sc is not None else '',
                 auc_rescue=auc(delta[use],sc[use]) if sc is not None else '')
            result.append(y)
            if group=='all':
                print(k,round(y['accuracy'],2),'%',round(y['relative'],4),'cost',str(y['auc_delta'])[:6])
                for i,q in enumerate(r):
                    individ.append(dict(sha=q['sha'],domain=q['domain'],id=q['id'],fold=folds[i],method=k,
                                        hit=h[i],cost=p['price'][i],go=int(p['go'][i]),score='' if sc is None else sc[i]))
        for variant in ['shift','other','key','value','mirror','challenge','r3','project','runnerup']:
            if variant not in ('project','runnerup') and variant not in r[0]['trace']['48']['branches']:continue
            zlist=[]
            for ix in np.flatnonzero(use):
                tr=r[ix]['trace']
                plain,future=[vector(tr[c]['branches']['plain']) for c in ('48','192')]
                if variant=='project':
                    probe=vector({'log':2*plain-vector(tr['48']['branches']['r3'])})
                elif variant=='runnerup':
                    probe=plain.copy()
                    ij=np.argsort(-plain)[:2]
                    probe[ij]=plain[ij[::-1]]
                else:probe=vector(tr['48']['branches'][variant])
                flip=plain.argmax()!=future.argmax()
                signed=contrast(plain,probe)
                zlist.append([float(plain.argmax()!=probe.argmax()),signed[1],signed[4],signed[5],float(flip),
                              float(flip and future.argmax()==probe.argmax()),float(np.argmax(probe-plain)==future.argmax() and flip)])
            if not zlist:continue
            u=np.array(zlist);m=u.mean(0)
            switches.append(dict(group=group,branch=variant,n=len(u),flip=m[0],signed=m[1],tv=m[2],kl=m[3],flip_future=m[4],
                           flipped_correct=int(u[:,5].sum()),top_change=int(u[:,6].sum()),future_change=int(u[:,4].sum())))
    table(str(dest)+'-summary.csv',result)
    table(str(dest)+'-decisions.csv',individ)
    table(str(dest)+'-switches.csv',switches)
    return choices
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('paths',nargs='+')
    a.add_argument('--dest',default='results/bt-pilot')
    cfg=a.parse_args()
    records=read(cfg.paths)
    assert all(r['split']=='train' for r in records),'Keep test cases sealed'
    report(records,cfg.dest)
