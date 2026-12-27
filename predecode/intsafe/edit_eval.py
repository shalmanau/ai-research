"""Replay the DK ledger, including full-loop wall times. No model needed."""
import random,sys,gzip,json
from pathlib import Path
from intsafe.consistency_eval import dump,interval
def ratios(xs,ys,N=20000):
    assert len(xs)==len(ys) and min(xs)>0 and min(ys)>0
    rng=random.Random(920047)
    ids=range(len(xs));r=[]
    for _ in range(N):
        batch=rng.choices(ids,k=len(xs))
        r.append(sum(xs[i] for i in batch)/sum(ys[i] for i in batch))
    r.sort()
    return sum(xs)/sum(ys),r[N//40],r[-N//40-1]
def compare(records,ref):
    assert len(records)==len(ref)
    n=len(records)
    out={}
    for metric in ('words','visible','natural'):
        cnt=sum(u[metric]!=v[metric] for u,v in zip(records,ref))
        out[metric]=cnt;out[metric+'_ci']=interval(cnt,n)
    for k in ('logits','kv'):
        assert all(len(a[k])==len(b[k]) for a,b in zip(records,ref))
        out[k]=sum(x!=y for a,b in zip(records,ref) for x,y in zip(a[k],b[k]))
        out[k+'_first']=sum(a[k][0]!=b[k][0] for a,b in zip(records,ref))
    return out
def evaluate(path):
    data=json.load(gzip.open(path));r=data['runs'];n=len(r)
    assert data['complete'] and n==data['n']==len(set(x['document'] for x in r))
    assert n==len(set(x['prompt'] for x in r))
    out=[];L=data['limit'];assert L==32
    ref=[x['arms']['serial'] for x in r]
    for k in ('base','aligned','serial'):
        arms=[x['arms'][k] for x in r]
        for x,t in zip(r,arms):
            assert x['source_len']>=32 and x['length']<=320
            assert len(t['words'])==len(t['logits'])==len(t['kv'])==L
            assert len(t['natural'])==len(t['visible'])==64
            assert all(len(h)==64 for h in t['logits']+t['kv'])
            assert abs(sum(z[2] for z in t['schedule'])-t['runtime'])<1e-10
            assert t['seconds']>=t['runtime']
            total=0
            for width,s,u in t['schedule']:
                assert width in (1,8) and (k!='serial' or width==1)
                assert 1<=s<=width and 0<u and total+width<=L
                total+=s
            assert total==L
        group=dict(arm=k,n=n,positions=n*L,**compare(arms,ref))
        calls=[w for a in arms for w in a['schedule']]
        group.update(calls=len(calls),blocks=sum(w[0]==8 for w in calls),used=sum(w[1]-1 for w in calls),
            covered=sum(any(w[0]==8 for w in a['schedule']) for a in arms),early=sum(t['stop']<33 for t in arms))
        assert group['used']+group['calls']==L*n
        for arm,key,pre in [('loop','seconds',False),('ort','runtime',False),('total','seconds',True)]:
            p=[a['prefill'] if pre else 0 for a in r]
            a,b=[[z[key]+u for z,u in zip(lst,p)] for lst in (ref,arms)]
            q,lo,hi=ratios(a,b)
            group[arm]=sum(b);group[arm+'_ratio']=q;group[arm+'_lo']=lo;group[arm+'_hi']=hi
        out.append(group)
        print(k,'words / visible / logit / KV',*[group[w] for w in ('words','visible','logits','kv')],
             'calls,blocks,used,covered',*[group[w] for w in ('calls','blocks','used','covered')],
             'loop, ratio, CI, total, ratio, CI',*[round(group[w+s],4) for w in ('loop','total') for s in ('','_ratio','_lo','_hi')])
    dump('results/dk-summary.csv',out)
if __name__=='__main__':evaluate(sys.argv[1] if len(sys.argv)>1 else 'data/dklocal/dk-smol.json.gz')
