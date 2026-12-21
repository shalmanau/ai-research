"""Recheck decisions independently, without training or using torch model outputs."""
from pathlib import Path
from itertools import product,combinations_with_replacement
import json
import pandas as pd
import numpy as np
from demo import play

ROOT=Path(__file__).resolve().parent
triples=list(combinations_with_replacement(range(10),3))

def all_correct(t,zero=False):
    # Test the invariant that each reachable symbol unambiguously encodes
    # a carry, obtained by querying the network on a blank column.
    current={int(t[0,-1,1]) if zero else t.shape[1]-1}
    visited=set()
    while current:
        s=current.pop()
        visited.add(s)
        c=int(t[0,s,0])
        if s==t.shape[1]-1 and c!=0:
            return False
        if zero and s==t[0,-1,1] and c!=0:
            return False
        for i,col in enumerate(triples):
            digit,nxt=map(int,t[i,s])
            if digit+10*int(t[0,nxt,0])!=sum(col)+c:
                return False
            if nxt not in visited:
                current.add(nxt)
    return True

def validate():
    def read(file):
        return pd.read_csv(ROOT/file).set_index(['mode','seed'])
    d,z=read('results.csv'),read('warmup.csv')
    r=read('repeat.csv')
    a=dict(np.load(ROOT/'machines.npz'))
    b=dict(np.load(ROOT/'repeat_machines.npz'))
    assert len(d)==len(z)==len(a)==60 and len(b)==len(r)==40
    for (mode,seed),row in d.iterrows():
        t=a[f'{mode}_{seed}']
        assert all_correct(t)==row.certified
        assert all_correct(t,True)==z.loc[(mode,seed),'warm_ok']
    for (mode,seed),row in r.iterrows():
        t=b[f'{mode}_{seed}']
        assert all_correct(t)==row.plain
        assert all_correct(t,True)==row.zero
    # At most 9 states on each side after the first real column.
    # An error has a witness with <= 20 real columns, and appending
    # zeros preserves any previously incorrect emitted digit.
    exact=pd.read_csv(ROOT/'exact.csv',dtype={'successes':str})
    assert len(exact)==2*132*2*19 and (exact.successes.map(int)<=10**60).all()
    g=exact.groupby(['mode','sender','receiver','method'])
    assert g.cut.nunique().eq(19).all() and g.certified.nunique().eq(1).all()
    full=exact.successes.eq(str(10**60)).groupby(
        [exact[k] for k in ['mode','sender','receiver','method']]).all()
    assert (full==g.certified.first()).all()
    for r in exact.query("cut == 10").itertuples():
        left,right=a[f'{r.mode}_{r.sender}'],a[f'{r.mode}_{r.receiver}']
        both=bool(d.loc[(r.mode,r.sender),'certified'] and d.loc[(r.mode,r.receiver),'certified'])
        if both:
            compatible=np.array_equal(left[0,:3,0],right[0,:3,0])
            assert r.certified==int(compatible or r.method=='translated')
    exported=json.loads((ROOT/'demo.json').read_text())
    for i,tri in enumerate(triples):
        assert exported['table'][''.join(map(str,tri))]==a[exported['model']][i].tolist()
    for terms in product(range(40),repeat=3):
        assert int(play(exported,[str(x) for x in terms])[0])==sum(terms)
    assert play(exported,['9'*1000]*3)[0]==str(3*int('9'*1000))
    print('Проверено 100 автоматов на двух стартах, все 220 строк demo.json, 64 000 примеров и сумма с 1 000 разрядов.')

if __name__=='__main__':
    validate()
