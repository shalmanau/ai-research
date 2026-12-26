from collections import defaultdict
from pathlib import Path
import numpy as np,csv,sys,gzip
def evaluate(f):
    m=defaultdict(list)
    with (gzip.open(f,'rt') if str(f).endswith('.gz') else Path(f).open()) as stream:
        for x in csv.DictReader(stream):m[x['pool']].append(x)
    outputs=[]
    for base,xs in m.items():
        b={k:np.array([int(x[k]) for x in xs]) for k in xs[0] if k not in ('pool','id')}
        assert len({x['id'] for x in xs})==len(xs)
        assert np.all(b['exact']==b['oracle'])
        for k in ('single','uncut','fresh','capped'):assert np.all(b[k]>=b['oracle'])
        assert np.all(b['fresh']>=b['uncut'])
        c=b['exact'];n=c.sum()
        rec=dict(pool=base,n=len(xs),tokens=b['tokens'].sum(),width=xs[0]['width'],budget=xs[0]['budget'],
                 calls=n,mean_nodes=b['exact_nodes'].sum()/n,extras=b['extra_steps'].sum(),
                 peak=b['peak'].max(),over=b['over'].sum(),runs_over=(b['over']>0).sum(),
                 mean_depth=b['depth'].sum()/n,mean_extra=(b['exact_nodes']-b['new_nodes']).sum()/n,
                 lost_prefixes=b['affected_prefix'].sum(),max_gap=b['max_gap'].max(),
                 lost_streams=(b['affected_prefix']>0).sum(),max_cap=b['cap_gap'].max(),
                 lost_capped=(b['affected_cap']>0).sum())
        for k in ('single','uncut','fresh','capped'):
            rec[k]=b[k].sum();rec['wins_'+k]=(b[k]>c).sum()
            rec['save_'+k]=100*np.mean([1-c[b['task']==t].sum()/b[k][b['task']==t].sum() for t in np.unique(b['task'])])
        outputs.append(rec)
        print('%s single %i uncut %i fresh %i oracle %i gain %.3f%% %.2f nodes +%.3f high %d spills %d lost fresh %d lost capped %d'%(
            base,rec['single'],rec['uncut'],rec['fresh'],n,rec['save_single'],rec['mean_nodes'],rec['mean_extra'],rec['peak'],rec['runs_over'],rec['lost_streams'],rec['lost_capped']))
    with Path(str(f).removesuffix('.gz')).with_suffix('.summary.csv').open('w') as stream:
        wr=csv.DictWriter(stream,fieldnames=outputs[0]);wr.writeheader();wr.writerows(outputs)
if __name__=='__main__':
    for x in sys.argv[1:]:evaluate(x)
