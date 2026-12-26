from collections import defaultdict
from pathlib import Path
import numpy as np,csv,sys
def evaluate(f):
    m=defaultdict(list)
    with Path(f).open() as stream:
        for x in csv.DictReader(stream):m[x['base'],x['alt']].append(x)
    outputs=[]
    for (base,alt),xs in m.items():
        b={k:np.array([int(x[k]) for x in xs]) for k in xs[0] if k not in ('base','id','alt')}
        assert len({x['id'] for x in xs})==len(xs)
        assert np.all(b['guard_max']<=1)
        if base in ('bank','deep_all'):
            assert max(b['changed'])==max(b['reset_mismatch'])==0 and max(b['prefix_max'])<=1
        worst=int(b['prefix_max'].argmax());w=xs[worst]
        ref=b['ref']
        rec=dict(base=base,alt=alt,n=len(xs),ref=ref.sum(),cuts=b['cuts'].sum(),incompatible=b['changed'].sum(),
             earlier=b['earlier'].sum(),failures=b['fail_prefix'].sum(),bad_streams=(b['fail_prefix']>0).sum(),
             max_prefix=b['prefix_max'].max(),max_end=b['end_max'].max(),uid=w['id'],start=w['pos'],cut=w['cut'],
             switched=b['reset'].sum(),regressions=(b['reset_max']>1).sum(),restart_worst=b['reset_max'].max(),
             paid=b['guarded'].sum(),paid_worst=b['guard_max'].max(),changed=(b['reset']!=b['guarded']).sum())
        outputs.append(rec)
        print(base,alt,*(rec[k] for k in ['incompatible','earlier','failures','bad_streams','max_prefix','max_end','regressions','restart_worst','paid_worst']))
    with Path(f).with_suffix('.summary.csv').open('w') as stream:
        wr=csv.DictWriter(stream,fieldnames=outputs[0]);wr.writeheader();wr.writerows(outputs)
if __name__=='__main__':
    for x in sys.argv[1:]:evaluate(x)
