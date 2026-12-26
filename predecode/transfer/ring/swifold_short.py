"""Exploratory cross-run comparison of early starts with deeper native and temperature runs."""
from swifold_audit import ROOT,HSTART,OUT,FIELDS,S,SIGNS,sign_p,write
import json
import numpy as np

def load(split):
    a,b=(json.loads((root/'manifest.json').read_text()) for root in (ROOT,HSTART))
    assert all(a[k]==b[k] for k in ('fields','T','model','tokenizer_sha','config_sha'))
    assert a['input'][split]==b['input'][split]
    assert list(FIELDS)==a['fields']
    with np.load(HSTART/f'{split}.npz') as prev:
        out={}
        for k in (5,6,7,8):
            with np.load(ROOT/f'{split}-{k}.npz') as f:
                assert np.array_equal(f['teacher'],prev['10_native'])
                for key in ('native','hstart'):
                    name=f'{k}_{key}'
                    if k>=7:assert np.array_equal(f[key],prev[name])
                    out[name]=f[key].astype(float)
        for k in (7,8,9):
            name=f'{k}_temp'
            assert np.array_equal(prev[name][:,:,:2],prev[f'{k}_native'][:,:,:2])
            out[name]=prev[name].astype(float)
        out['9_native']=prev['9_native'].astype(float)
        out['10_native']=prev['10_native'].astype(float)
        assert all(m.shape==(48,127,4) and np.isfinite(m).all() for m in out.values())
    return out

def main():
    rows=[]
    for seed,split in enumerate(('test_extra','news_extra'),start=8652):
        data=load(split)
        rng=np.random.default_rng(seed)
        weights=rng.multinomial(48,np.full(48,1/48),size=20000)/48
        for start,end in ((4,127),(0,127),(4,16),(16,32),(32,64),(64,96),(96,127)):
            stats={k:v[:,start:end].mean(1)*S for k,v in data.items()}
            for k in (5,6):
                left=f'{k}_hstart'
                for depth in range(k,11):
                    for mode in ('native','temp'):
                        right=f'{depth}_{mode}'
                        if right not in stats:continue
                        x=(stats[left]-stats[right])*SIGNS
                        quant=np.quantile(weights@x,[.025,.975,.025/8,1-.025/8],axis=0)
                        q=dict(split=split,start=start,end=end,left=left,right=right)
                        for j,f in enumerate(FIELDS):
                            q[f+'_gain']=x[:,j].mean()
                            for i,tag in enumerate(('lo','hi','lo8','hi8')):q[f+'_'+tag]=quant[i,j]
                            q[f+'_wins']=int((x[:,j]>0).sum())
                            q[f+'_sign_p']=sign_p(x[:,j])
                        rows.append(q)
                        if (start,end)==(4,127) and depth<=k+2:
                            print(split,left,right,'NLL %+.5f [%+.5f, %+.5f] KL %+.5f [%+.5f, %+.5f] acc %+.2f [%+.2f, %+.2f]'%
                                  tuple(q[f+'_'+tag] for f in ('nll','kl','accuracy') for tag in ('gain','lo','hi')))
    write(rows,OUT/'cross.csv')
    print('cross-depth comparisons',len(rows))
if __name__=='__main__':main()
