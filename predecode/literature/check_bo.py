"""Independent BO checks. Does not read task scores or load model files."""
from pathlib import Path
import numpy as np
import csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'reports' / 'native' / 'axis'


def read(tag,k):
    with np.load(ROOT/f'{tag}-candidate.npz',allow_pickle=False) as ff:
        bank=dict(zip(ff['labels'],ff['embeddings'].astype('d')))
        q=ff['q'].astype('d')
    with (ROOT/f'{tag}-signal.csv').open() as f:
        rows={r['key']:r for r in csv.DictReader(f)}
    with (ROOT/f'{tag}-autonomous.csv').open() as f:
        st=list(csv.DictReader(f))[1]
    assert set(rows)==set(bank) and np.array_equal(bank['avg'],q)
    i=np.argmax(abs(q));e=q[i]**2/(q@q);ang=np.degrees(np.arccos(np.sqrt(e)))
    assert int(st['step'])==2 and int(st['unit'])==i and abs(float(st['part1'])-e)<1.e-6
    print(tag,'axis',i,'q_i',q[i],'norm',np.linalg.norm(q),'fraction',e,'angle',ang)
    assert np.array_equal(bank['one'],-bank['flip'])
    assert np.array_equal(np.roll(bank['one'],643),bank['other'])
    assert np.count_nonzero(bank['one'])==1 and bank['one'][i]!=0.
    for key,v in bank.items():
        a=rows[key];m=np.count_nonzero(v)
        assert int(a['nonzero'])==m
        if m==1:
            assert np.flatnonzero(v)[0]==int(a['index'])
            assert np.remainder(v[v!=0].view('i8'),2**(52-7)).max()==0
        assert np.isclose(float(a['inputnorm']),np.linalg.norm(v),rtol=3.e-6)
        assert np.isclose(float(a['joint']),.5*(float(a['key_error'])+float(a['value'])),rtol=3.e-6)
    best=min((r for r in rows if int(rows[r]['nonzero'])==1),key=lambda r:float(rows[r]['joint']))
    for key in ('one','norm','zero','flip','other','token',best):
        r=rows[key];joint=float(r['joint']);later=float(r['later'])
        first=k*joint-(k-1)*later
        print(tag,key,r['index'] or 'NA','norm',r['inputnorm'],'KV',*[round(v,6) for v in (joint,first,later)])
        assert first>=-1.e-5


def static_floor(t):
    # t shape [steps, physical layers, key/value, width]
    norm2=(t**2).sum(-1)
    w=1./np.maximum(norm2,1.e-8)
    ws=w.sum(0)
    num=np.einsum('slv,slvd->lvd',w,t)
    best=num/ws[...,None]
    least=((w*norm2).sum(0)-(num**2).sum(-1)/ws).mean()/len(t)
    return best,least,w


def test():
    rng=np.random.default_rng(12826)
    for K,L in [(8,2),(3,28)]:
        for i in range(10):
            t=rng.normal(size=(K,L,2,18))
            t[0]*=0. if i%2 else 1.e-5
            z,lower,w=static_floor(t)
            v=rng.normal(size=t.shape[1:])
            loss=lambda v: np.mean(w*((t-v)**2).sum(-1))
            assert abs(lower-loss(z))<1.e-9 and 0<=lower<=1.+1.e-12
            assert np.isclose(loss(v),lower+np.mean(w*((v-z)**2).sum(-1)))
            # Zero prefix in a bias-free first step of an arbitrary head.
            logits=rng.normal(size=(12,45));p=np.exp(logits);z=p.sum(-1,keepdims=True)
            values=rng.normal(size=(45,62))
            out=(p/z)@values
            shifted=np.column_stack([p,np.ones(len(p))]);shifted/=shifted.sum(-1,keepdims=True)
            with_zero=shifted@np.vstack([values,np.zeros(values.shape[1])])
            assert np.max(np.abs(with_zero-out*z/(z+1)))<1.e-12
    print('20 weighted constant lower bounds and zero-prefix identities passed')


if __name__=='__main__':
    test()
    read('muon',8)
    read('ouro',3)
