"""Model-free rational certificates for held-out DG/CZ records.

No ORT, network, floating-point logarithm or exponential is needed to derive
the lower bounds. Run in indexbridge. Input comes from public model audits.
"""
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
from collections import Counter
import json,gzip,math,base64,struct,zlib

RAW=4096
D=RAW*4
B=1<<112


def ceil(q):
    return -((-q.numerator)//q.denominator)


def upper(sign):
    t=Q(sign,D)
    s=sum((t**j/math.factorial(j) for j in range(7)),Q())
    if sign>0:s+=t**7/math.factorial(7)/(1-t/8)
    return ceil(s*B)


@lru_cache(maxsize=64)
def power(sign,j):
    if j==0:return upper(sign)
    x=power(sign,j-1)
    return (x*x+B-1)//B


@lru_cache(maxsize=110000)
def exponential(k):
    if k==0:return B
    sign=1 if k>0 else -1
    x=B
    while k:
        j=abs(k).bit_length()-1
        x=(x*power(sign,j)+B-1)//B
        k-=sign*(1<<j)
    return x


def certificate(item,offer,index,n,temperatures):
    assert offer['b']==item['b'] and offer['first']['hash']==item['hash']
    content=zlib.decompress(base64.b64decode(item['upper_histogram'],validate=True))
    assert 8<=len(content)<=8*n and len(content)%8==0
    pairs=list(struct.iter_unpack('<ii',content))
    assert all(-40000000<k<40000000 and freq>=1 for k,freq in pairs)
    assert sum(freq for k,freq in pairs)==n and any(k==0 for k,_ in pairs)
    assert all(a[0]<b[0] for a,b in zip(pairs,pairs[1:]))
    if index<3:
        # Distances between the exact float32 values as represented in
        # JSON, rounded up after advancing the rounded binary64 difference.
        q=offer['head'][index]
        known=Counter(0 if v==q else math.ceil(math.nextafter((v-q)*RAW,math.inf)) for v in offer['head'])
        freq=dict(pairs)
        assert all(freq.get(k,0)>=r for k,r in known.items())
    out=[]
    for t in temperatures:
        mult=4/Q(str(t))
        assert mult.denominator==1 and mult>0
        sub=Q(B,sum(freq*exponential(k*mult.numerator) for k,freq in pairs))
        assert sub<=1
        out.append(sub)
    return out


def down(z):
    return z.numerator*10**12//z.denominator


def aggregate_tag(tag):
    base=json.loads(gzip.decompress(Path('../data/czlocal/cz-'+tag+'.json.gz').read_bytes()))
    assert base['start']==32 and len(base['runs'])==base['count']==192
    n=json.loads(Path('../cache/cq/'+tag+'-config.json').read_text())['vocab_size']
    p=Path('../data/dglocal/dg-'+tag+'.json.gz')
    if not p.exists():return {'no_dg':True,'margin_bound':margins(base,n)}
    d=json.loads(gzip.decompress(p.read_bytes()))
    for key in ('tag','model','cpu','version','threads','start','count','flag'):assert d[key]==base[key]
    assert d['temperatures'][0]==1
    if d['complete']:assert len(d['runs'])==192
    initials=[];extended=[]
    for j,row in enumerate(d['runs']):
        old=base['runs'][j]
        assert row['size']==n and row['a']==old['a']
        assert row['state']==old['digest'] and row['document']==old['document']
        assert [x['b'] for x in row['offers']]==old['candidates']
        for before,after in zip(old['arms']['base']['two']['outputs'],row['offers']):
            assert before['hash']==after['first']['hash']
            assert before['candidate']==after['b']
        proposals=row['offers']+row.get('more',[])
        assert len(proposals) in (3,16)
        assert len(proposals)==len(set(z['b'] for z in proposals))
        for i in range(len(d['temperatures'])):
            assert math.fsum(y['p'][i] for y in row['offers'])==row['mass'][i]
            if len(proposals)==16:
                assert math.fsum(y['p'][i] for y in proposals)==row['mass16'][i]
        initials.append(row['mass'][0])
        if 'more' in row:extended.append(row['mass16'][0])
    records=[]
    if d['complete']:
        order=sorted(range(len(d['runs'])),key=lambda i:-initials[i])
        assert set(order[:d['extra']])=={j for j,v in enumerate(d['runs']) if 'more' in v}
        expected={order[0]}
        if d['extra']:expected.add(max(order[:d['extra']],key=lambda i:d['runs'][i]['mass16'][0]))
        assert expected=={r['i'] for r in d['proofs']}
    for item in d['proofs']:
        row=d['runs'][item['i']]
        assert row['document']==item['document']
        proposals=row['offers']+row.get('more',[])
        assert len(proposals)==len(item['reversed'])
        temps=d['temperatures'][:6]
        vals=[certificate(x,y,j,n,temps) for j,(x,y) in enumerate(zip(reversed(item['reversed']),proposals))]
        for h,t in enumerate(temps):
            for k in sorted({3,len(vals)}):
                val=sum(r[h] for r in vals[:k])
                assert val<=sum(Q(y['p'][h]) for y in proposals[:k])+Q(1,10**11)
                records.append(dict(terms=k,temperature=t,trillionths=down(val),over_one=val>1,over_threshold=val>Q(101,100),
                                 log_ratio_lower_trillionths=down(2*(val-1)/(val+1)) if val>1 else None))
    return dict(margin_bound=margins(base,n),n=len(d['runs']),complete=d['complete'],proofs=records,
                floating_max=max(initials),floating_three=sum(x>1.01 for x in initials),
                extension_n=len(extended),floating_ext_max=max(extended,default=None),
                floating_sixteen=sum(x>1.01 for x in extended))


def margins(base,n):
    m=(n-2).bit_length()
    guard=Q(7*m,5)
    thresholds=[]
    cases={'double':0,'cycle':0}
    for r in base['runs']:
        data=r['arms']['base']['two']
        f={x['candidate']:x['token'] for x in data['outputs']}
        gaps={x['candidate']:Q(math.nextafter(x['gap'],-math.inf)) for x in data['outputs']}
        assert all(g>0 for g in gaps.values())
        fixed=sorted((gaps[t] for t,v in f.items() if t==v),reverse=True)
        if len(fixed)>=2:
            thresholds.append((fixed[0]+fixed[1])/guard)
            cases['double']+=1
        if any(f.get(v)==t and v!=t for t,v in f.items()):cases['cycle']+=1
    return dict(vocabulary=n,strict=cases,thresholds_trillionths=sorted(map(down,thresholds)),
                count_at_001=sum(t>=Q(1,1000) for t in thresholds),
                count_at_01=sum(t>=Q(1,100) for t in thresholds))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    out={tag:aggregate_tag(tag) for tag in ('smol','qwen')}
    print(json.dumps(out))
    Path('review_mass.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
