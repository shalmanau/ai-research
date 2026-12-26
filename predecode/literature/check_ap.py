"""Independent AP bookkeeping, block selection and paired-effect check.
Uses only existing scores and model config, no weights or text.
"""
from pathlib import Path
import numpy as np
import csv, json, hashlib
P=Path('reports/first-skip')


def data(path):
    print(path.name,'sha256',hashlib.sha256(path.read_bytes()).hexdigest())
    with path.open(newline='') as f:return list(csv.DictReader(f))


def ranks(x):
    y=x[:,None]-x[None,:]
    return np.sum(y>0,axis=1)+.5*np.sum(y==0,axis=1)


def model(tag,cfgname):
    print('\nmodel',tag)
    raw=data(P/(tag+'-scores.csv'))
    layers=np.arange(1,len(raw)-1)
    q=len(raw)//6
    cols={k:np.array([float(a[k]) for a in raw])[1:-1] for k in ('bi','noise','single','firstword')}
    cols['bi-no0']=(128*cols['bi']-cols['firstword'])/127.
    choices={}
    for k,x in cols.items():
        order=np.argsort(x,kind='stable')
        choices[k]=tuple(sorted(layers[order[:q]]))
        rho=np.corrcoef(ranks(cols['bi']),ranks(x))[0,1]
        gap=x[order[q]]-x[order[q-1]]
        print(k,'r(BI)',f'{rho:.5f}','gap',f'{gap:.5g}','layers',','.join(map(str,choices[k])))
    assert choices['bi-no0']==choices['bi']
    choices['spaced']=tuple((len(raw)-2*q)//2+2*j for j in range(q))
    choices['gap']=tuple((len(raw)-q)//2+j for j in range(q))
    path=P/(tag+'-pilot.npz')
    print(path.name,'sha256',hashlib.sha256(path.read_bytes()).hexdigest())
    with np.load(path,allow_pickle=False) as f:
        arrays={k:f[k].astype('d') for k in f}
    entries=data(P/(tag+'-pilot.csv'))
    assert len(entries)==len(arrays)
    print('rule,kl_skip,kl_first,F_first,delta_nll,F_second,F_foreign,F_first4')
    scores={}
    for row in entries:
        name,kind=row['rule'],row['modification']
        A=arrays[name+'_'+kind]
        assert A.shape==(1,59,4)
        assert np.isin(A[:,:,:2],[0.,1.]).all() and np.isfinite(A).all()
        acc,correct,nll,kl=A.mean((0,1))*[100.,100.,1.,1.]
        if name=='native':F=0.
        else:
            assert tuple(map(int,row['skips'].split('-')))==choices[name]
            F=1.-kl/arrays[name+'_skip'][:,:,3].mean()
        np.testing.assert_allclose([acc,correct,nll,kl,F],
             [float(row[k]) for k in ('agree','accuracy','nll','kl','F')],atol=1.e-10,rtol=1.e-10)
        scores[name,kind]=(nll,kl,F)
    for rule in ('bi','spaced','gap','noise','single','firstword'):
        a=scores[rule,'skip'];b=scores[rule,'first']
        extras=[scores.get((rule,k),(0,0,float('nan')))[2] for k in ('second','foreign','first4')]
        print(rule,*(f'{x:.7g}' for x in [a[1],b[1],b[2],b[0]-a[0],*extras]))
    source=Path('cache')/cfgname/'config.json'
    if source.is_file():
        cfg=json.loads(source.read_text())
        d=cfg['hidden_size'];kv=d*cfg['num_key_value_heads']//cfg['num_attention_heads']
        V=cfg['vocab_size']
        per=2*2*(len(raw)-q)*kv
        print('KV BF16 bytes per ID, all embedding rows',per,V*per,'skipped deltas bytes',2*q*d,2*q*d*V)


if __name__=='__main__':
    model('raw','SmolLM2-135M')
    model('q05','Qwen2.5-0.5B-Instruct')
