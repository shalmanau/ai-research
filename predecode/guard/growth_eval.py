from collections import defaultdict
from pathlib import Path
import numpy as np,csv,sys
def evaluate(f):
    m=defaultdict(list)
    with Path(f).open() as stream:
        for x in csv.DictReader(stream):m[x['source'],x['short'],x['long']].append(x)
    outputs=[]
    for (base,small,large),xs in m.items():
        b={k:np.array([int(x[k]) for x in xs]) for k in xs[0] if k not in ('source','id')}
        assert len({x['id'] for x in xs})==len(xs)
        assert np.all(b['safe_peak']==0) and np.all(b['safe']<=b['ref'])
        if base=='bank':assert max(b['raw_peak'])==0 and max(b['repairs'])==0
        worst=int(b['raw_peak'].argmax());w=xs[worst]
        ref=b['ref']
        rec=dict(base=base,small=small,large=large,n=len(xs),tokens=b['tokens'].sum(),ref=ref.sum(),
                calls=b['raw'].sum(),safe=b['safe'].sum(),prefix=(b['raw_peak']>0).sum(),full=(b['raw']>ref).sum(),
                max_p=b['raw_peak'].max(),max_end=max(0,(b['raw']-ref).max()),uid=w['id'],start=w['witness'],
                pos_ref=(ref+b['nodes']).sum(),pos_raw=(b['raw']+b['raw_nodes']).sum(),pos_safe=(b['safe']+b['safe_nodes']).sum(),
                repairs=b['repairs'].sum(),affected=(b['repairs']>0).sum(),win=(b['safe']<b['raw']).sum(),
                lose=(b['safe']>b['raw']).sum(),safe_p=b['safe_peak'].max())
        outputs.append(rec)
        print(base,small,large,*(rec[k] for k in ['ref','calls','safe','prefix','full','max_p','max_end','win','lose']))
    with Path(f).with_suffix('.summary.csv').open('w') as stream:
        wr=csv.DictWriter(stream,fieldnames=outputs[0]);wr.writeheader();wr.writerows(outputs)
if __name__=='__main__':
    for x in sys.argv[1:]:evaluate(x)
