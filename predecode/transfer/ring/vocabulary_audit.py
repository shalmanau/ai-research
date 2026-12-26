"""Small full-vocabulary pilot audit, retaining separate windows and first-position trajectory."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,json,csv,sys
import numpy as np
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results/ring/vocabulary/validation-2-48')
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))

def save(rows,name):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def main():
    docs=json.loads((root/'meta.json').read_text())
    scores=read('scores.csv');orbit=read('orbit.csv')
    fields=['agree','accuracy','nll','kl']
    assert docs['fields']==fields and docs['single_error']<1e-4
    assert len({q[0] for q in docs['docs']})==docs['n']
    with np.load(root/'windows.npz') as file:
        data={k:file[k].astype(float) for k in file.files}
    assert len(scores)==3*len(data)
    for name,x in data.items():
        assert x.shape==(3,docs['n'],docs['T']-5,4) and np.isfinite(x).all()
        assert np.isin(x[:,:,:,:2],(0.,1.)).all()
        assert (x[:,:,:,2:]>=-1e-4).all()
    for r in scores:
        x=data[r['method']][int(r['depth'])-8].mean((0,1))
        assert np.allclose(x,[float(r[k]) for k in fields],atol=1e-7)
    ref=data['native']
    assert np.allclose(ref[2,:,:,0],1) and np.allclose(ref[2,:,:,3],0,atol=1e-5)
    assert len(orbit)==11*len(data)
    for name in ('first1','first2','all1','rest1','second1'):
        rows=[r for r in orbit if r['method']==name]
        if rows:
            delta={'first1':1,'first2':2,'all1':1}.get(name,0)
            assert all(int(r['reference'])==delta+int(r['step']) for r in rows)
            print(name,'max first relative difference',max(float(r['relative']) for r in rows))
    effects=[]
    for name,x in data.items():
        for j in range(3):
            y=x[j];a=y.mean((0,1));baseline=ref[j].mean((0,1))
            improve=(ref[j,:,:,2]-y[:,:,2]).mean(1)
            kl_gain=1-a[3]/baseline[3] if j!=2 else np.nan
            q=dict(method=name,depth=8+j,agree=100*a[0],accuracy=100*a[1],nll=a[2],kl=a[3],
                   gain_nll=improve.mean(),gain_kl=kl_gain,mean_delta_to_native10=a[2]-ref[2,:,:,2].mean(),
                   beneficial_windows=int((improve>0).sum()),windows=len(y))
            if docs['n']==2:q.update(gain_nll_0=improve[0],gain_nll_1=improve[1])
            q['pilot_pass']=bool((name,8+j) in (('first1',9),('first2',8)) and improve.mean()>=.2 and kl_gain>=.2 and (improve>0).all())
            effects.append(q)
            if (name,8+j) in (('first1',9),('first2',8)):print('primary',q)
    save(effects,'comparison.csv')
    print('full vocabulary',docs['vocab'],'methods',len(data),'rows',len(scores),'positions',docs['n']*(docs['T']-5))
    print('passed pilot',any(r['pilot_pass'] for r in effects))

if __name__=='__main__':main()
