"""Recompute the first-token observation from the per-token state statistics, without inference."""
import numpy as np
from pathlib import Path
import math,csv
def wilson(p,n,z=1.959963985):
    centre=p+z*z/2/n
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    q=1+z*z/n
    return max(0,(centre-h)/q),min(1,(centre+h)/q)
def verify(folder):
    with open(folder/'summary.csv') as f:raw=list(csv.DictReader(f))
    ret=[];by={};ids=None
    for model in dict.fromkeys(r['model'] for r in raw):
        meta=[r for r in raw if r['model']==model]
        file=folder/(model+'.npz')
        with np.load(file) as h:
            n=int(meta[0]['n']);depth=int(h['L']);start=int(h['start'])
            assert n==256 and len(np.unique(h['token']))==n+1
            if ids is None:ids=h['token']
            assert np.array_equal(ids,h['token'])
            assert np.array_equal(h['scale'],[.5,1.,2.])
            cos=h['cos'][:,:,:n].astype('d')
            loc=h['length'][:,:,:n]
            assert np.isfinite(cos).all() and (abs(cos)<=1.00001).all() and (loc>0).all()
            assert np.allclose(loc[0],h['pre'][-1,:n]*h['scale'][:,None],rtol=2e-6)
            bend=cos.argmin(0)+start+1
            for j,r in enumerate(meta):
                assert float(r['alpha'])==h['scale'][j]
                assert np.median(bend[j])==float(r['median_bend'])
                assert np.median(loc[:,j].argmin(0)+start)==float(r['median_min'])
                assert abs(float(r['median_cos'])-np.median(cos[:,j].min(0)))<2e-6
        fast,norm,slow=bend
        ordered=(fast<norm)&(norm<slow)
        by[model]=ordered
        lo,hi=wilson(ordered.mean(),n)
        med=np.median(bend,1)
        # Descriptive, not a held-out model of the escape dynamics.
        per=np.abs((norm-start)[None]*np.array([[.5],[2.]])+start-bend[[0,2]])
        ref=np.abs(norm-bend[[0,2]])
        r=meta[0];tag='ordinary' if model=='1B-Nonloop' else ('short' if depth<=3 else 'long')
        ret.append(dict(model=model,group=tag,pre=r['lead'],core=r['core'],tail=r['tail'],depth=depth,start=start,n=n,
               half=med[0],original=med[1],twice=med[2],median_ordered=int(med[0]<med[1]<med[2]),
               earlier=int((fast<norm).sum()),later=int((norm<slow).sum()),both=int(ordered.sum()),pct=100*ordered.mean(),
               wilson_low=100*lo,wilson_high=100*hi,bend_deg=float(np.rad2deg(np.arccos(cos[:,1].min(0).clip(-1,1))).mean()),
               baseline_shift_mae=ref.mean(),linear_shift_mae=per.mean(),within_one=(per<=1).mean(),
               normal_at_endpoint=float((norm==int(r['end'])).mean()),scaled_at_endpoint=float((slow==int(r['end'])).mean())))
    return ret,by
def main():
    rows,hit=verify(Path('data/yfirst')); more,h=verify(Path('reports/native/ydev-lee'))
    longest=[r for r in rows if r['group']=='long']
    print('tied eligible, ordered medians',len(longest),sum(x['median_ordered'] for x in longest))
    g=np.stack([hit[r['model']] for r in longest])
    assert g.shape==(11,256)
    print('same ID groups, mean matched per ID, distribution',g.sum(),g.size,g.mean(),np.bincount(g.sum(0),minlength=12))
    print('Lee',h['lee'].sum())
    with open('results/bends.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows+more)
    for r in rows+more:print(r['model'],int(r['half']),int(r['original']),int(r['twice']),r['both'],round(r['bend_deg'],1),round(r['linear_shift_mae'],2))
if __name__=='__main__':main()
