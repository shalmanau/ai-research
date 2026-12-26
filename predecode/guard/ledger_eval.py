from guard.eval import read
from pathlib import Path
import numpy as np,csv,sys
def evaluate(f):
    m=read(f);r0=m['calls']
    prior=Path(f).with_name(Path(f).name.replace('bz-ledger','by-dev').replace('bz-held-ledger','by-held').replace('bz-alt-ledger','by-alt'))
    if prior.is_file():
        by=read(prior)
        assert np.all(by['deep']['id']==r0['id']) and np.all(by['deep']['calls']==r0['ref'])
        assert np.all(by['reinvest']['calls']==r0['calls'])
        for k in ('always','fused'):assert np.all(by[k]['calls']==m[k]['calls'])
    table=[]
    for k,z in m.items():
        def saving(a,b):
            return 100*np.mean([1-a[z['task']==t].sum()/b[z['task']==t].sum() for t in np.unique(z['task'])])
        c=z['calls'];r=z['ref'];p=z['pos'];s=z['ref_pos'];a=z['rate'][0]
        if a>=0:assert np.all(z[f'peak_{a}']<=z['extra_calls']*a+z['extra_pos'])
        if k.startswith('axes'):
            assert np.all(z['peak_calls']<=z['extra_calls']) and np.all(z['peak_pos']<=z['extra_pos'])
        row=dict(policy=k,n=len(c),tokens=z['tokens'].sum(),ref=r.sum(),base_pos=s.sum(),calls=c.sum(),positions=p.sum(),
             delta_call=saving(c,r),delta_pos=saving(p,s),worst_call=z['peak_calls'].max(),worst_pos=z['peak_pos'].max(),
             n_call=(z['peak_calls']>0).sum(),n_pos=(z['peak_pos']>0).sum(),blocked=z['blocked'].sum())
        for unit in [0,1,4,16,64]:
            row[f'gain_{unit}']=saving(c*unit+p,r*unit+s)
            row[f'peak_{unit}']=z[f'peak_{unit}'].max()
        print('%-13s %7.2f %7.2f %7d %7d %7.2f %5d'%(k,row['delta_call'],row['delta_pos'],row['worst_call'],row['worst_pos'],
                  row[f'gain_{a if a>=0 else 16}'],row[f'peak_{a if a>=0 else 16}']))
        table.append(row)
    with Path(f).with_suffix('.summary.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=table[0]);w.writeheader();w.writerows(table)
if __name__=='__main__':
    for x in sys.argv[1:]:evaluate(x)
