from collections import defaultdict
from pathlib import Path
import numpy as np,csv,sys,gzip
def read(file):
    rows=defaultdict(list)
    with (gzip.open(file,'rt') if str(file).endswith('.gz') else open(file)) as f:
        for x in csv.DictReader(f):
            rows[x['policy']].append(x)
    keys=list(rows)
    ids=[x['id'] for x in rows[keys[0]]]
    assert len(set(ids))==len(ids)
    assert all([x['id'] for x in s]==ids for s in rows.values())
    packet={}
    for k,r in rows.items():
        packet[k]={c:np.array([int(a[c]) for a in r]) for c in r[0] if c not in ('base','policy','id')}
        packet[k]['id']=np.array(ids)
    return packet
def summarize(file):
    m=read(file)
    out=[]
    for k,r in m.items():
        def save(mask):
            a=r['calls'][mask];b=r['ref'][mask]
            return 100-100.*a.sum()/b.sum()
        gain=[save(r['task']==t) for t in np.unique(r['task'])]
        info=dict(name=k,samples=len(r['tokens']),tokens=int(r['tokens'].sum()),calls=int(r['calls'].sum()),
          overall=save(slice(None)),macro=np.mean(gain),
          **{['chat','math','code','stem'][int(t)]:v for t,v in zip(np.unique(r['task']),gain)},
          tpc=r['tokens'].sum()/r['calls'].sum(),draft=r['nodes'].sum()/r['calls'].sum(),
          fail=int((r['prefix_excess']>1).sum()),fail_end=int((r['calls']>r['ref']+1).sum()),
          max_excess=int(r['prefix_excess'].max()),worst_interval=int(r['interval_excess'].max()),
          slower=int((r['calls']>r['ref']).sum()),beat=int((r['calls']<r['ref']).sum()),
          forced=int(r['forced'].sum()))
        out.append(info)
        print('%12s %7d %6.2f %% '%(k,info['calls'],info['macro'])+' '.join('%6.2f'%v for v in gain)+
              ' max=%-4s >1=%-4s slower=%s'%(info['max_excess'],info['fail'],info['slower']))
    path=Path(str(file).removesuffix('.gz')).with_suffix('.summary.csv')
    with path.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
if __name__=='__main__':
    for p in sys.argv[1:]:summarize(p)
