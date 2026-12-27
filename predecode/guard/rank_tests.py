"""Frozen comparisons from CH. One resampling unit is a prompt, stratified by task."""
from pathlib import Path
import numpy as np,csv,sys
from collections import defaultdict
def main(path='results/ca-test.csv'):
    tab=defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['guard']=='0':
            tab[int(r['K']),r['mode']].append(r)
    seq=[(r['id'],int(r['task'])) for r in tab[16,'iid']];n=len(seq)
    assert len(set(seq))==n
    rng=np.random.default_rng(59187);B=10000
    group=np.array([q for i,q in seq])
    weights=np.zeros((B,n))
    for g in sorted(set(group)):
        m=sum(group==g)
        weights[:,group==g]=rng.multinomial(m,[1/m]*m,size=B)
    pieces=[(group==g,weights[:,group==g]) for g in sorted(set(group))]
    rows=[]
    for (k,key),v in sorted(tab.items()):
        assert [(r['id'],int(r['task'])) for r in v]==seq
        a=np.array([int(r['calls']) for r in v],float)
        for ref in ('iid','window'):
            w=tab[k,ref];b=np.array([int(r['calls']) for r in w],float)
            reduction=100*(1-a/b)
            lo,hi=np.quantile(weights@reduction/n,[.025,.975])
            macro=np.mean([100*(1-a[q].sum()/b[q].sum()) for q,w in pieces])
            tlo,thi=np.quantile(np.mean([100*(1-(w@a[q])/(w@b[q])) for q,w in pieces],axis=0),[.025,.975])
            row=dict(k=k,mode=key,ref=ref,n=n,calls=int(a.sum()),base=int(b.sum()),
                mean_task=macro,task_lo=tlo,task_hi=thi,mean_prompt=reduction.mean(),lo=lo,hi=hi,micro_mean=100*(1-a.sum()/b.sum()),
                wins=int(sum(a<b)),loss=int(sum(a>b)),largest=int(max(a-b)),failed_edges=int(v[0]['lag']))
            if k==16 and key in ('fixed_prob','onpolicy','conditional','value','factor'):
                print('%s/%s %.3f [%.3f %.3f], wins %d loss %d'%(key,ref,macro,tlo,thi,row['wins'],row['loss']))
            rows.append(row)
    with Path(path).with_suffix('.paired.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
if __name__=='__main__':main(*sys.argv[1:])
