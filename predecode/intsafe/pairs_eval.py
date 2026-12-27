"""Recheck the complete unit-test receipts, including negatively signed controls."""
import sys,gzip,json,collections,csv,math
from pathlib import Path
import numpy as np
from intsafe.zero_pairs import digits
def evaluate(path):
    d=json.loads(gzip.decompress(Path(path).read_bytes()))
    assert d['complete']
    runs=d['schedules'];meas=d['evaluations']
    cases=collections.defaultdict(list)
    for r in meas:cases[r['number']].append(r)
    print(path,d['version'],d['cpu']['model'],len(runs),len(meas),round(d['elapsed'],2),'s')
    assert len(runs)==112 and len(cases)<=112
    shapes=collections.defaultdict(set)
    totals=collections.Counter()
    seen=set()
    rows=[]
    for i,test in enumerate(runs):
        m,k,n=(test[q] for q in ('m','k','n'))
        mode=test['mode'];calls=test['calls'];seq=test['nonzero']
        assert i==test['number'] and calls==(k*digits(k)+n-1)//n and len(seq)==calls
        key=(m,k,n,test['flag'],test['permute'])
        assert key not in seen;seen.add(key)
        shapes[(k,n)].add((m,*key[-2:]))
        totals[mode]+=1;totals['calls']+=calls
        if mode=='invalid':
            assert not cases[i]
        elif mode=='exact':
            assert test['mate'] is None and not any(seq)
        else:
            assert min(seq)==max(seq)==m*n
            a=np.asarray(test['mate'])
            assert (a!=np.arange(k)).all() and np.array_equal(a[a],np.arange(k))
            if mode=='target' and not test['permute']:assert np.array_equal(a,np.arange(k)^1)
        if mode!='invalid':
            assert cases[i] and cases[i][0]['node']==-1
        for r in cases[i]:
            assert (r['wrong']==0)==(r['actual']==r['predicted'])
            assert r['cells']==m*n
            if r['counter_errors']==0:assert r['events']==r['readout']
        fields={q:sum(b[q] for b in cases[i]) for q in ('errors','cells','wrong','counter_errors','events','readout','minus128')}
        totals.update(fields)
        rows.append(dict(file=Path(path).name,version=d['version'],K=k,N=n,M=m,permuted=int(test['permute']),
                    flag=int(test['flag']),mode=mode,calls=calls,seconds=test['seconds'],**fields))
    assert len(shapes)==7 and all(len(g)==16 for g in shapes.values())
    print(dict(totals))
    for flag in (0,1):
        for permute in (0,1):
            t=[a for a in rows if a['flag']==flag and a['permuted']==permute]
            print('flag',flag,'changed order',permute,'layouts',dict(collections.Counter(a['mode'] for a in t)),
                  'all',[sum(q[h] for q in t) for h in ('cells','errors','wrong','counter_errors')])
    return rows,d['sha']
if __name__=='__main__':
    rows=[];sha=set()
    for path in sys.argv[1:]:
        data,h=evaluate(path);rows.extend(data);sha.add(h)
    assert len(sha)==1
    with open('results/cy-pairs.csv','w') as f:
        q=csv.DictWriter(f,fieldnames=rows[0]);q.writeheader();q.writerows(rows)
