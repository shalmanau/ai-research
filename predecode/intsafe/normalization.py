"""Verify the mass certificate without running a model or computing an exponential.
All upper bounds used by verify_histogram are calculated with integers only.
"""
import base64,zlib,sys,struct,gzip,json,math,statistics
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
from intsafe.consistency_eval import dump
BITS=76
UNIT=1<<BITS
@lru_cache(400000)
def exp_up(i):
    # x=i/4096. exp(x) <= (1-x/2**24)**(-2**24) for x<2**24 by log(1-u)<=-u.
    # Round the reciprocal up by integer division, then each square upwards.
    den=(1<<36)-i
    assert den>0
    v=((UNIT<<36)+den-1)//den
    assert 0<v<2*UNIT and -2**31<=i<2**31
    for _ in range(24):
        v=(v*v+UNIT-1)>>BITS
    return v
def verify_histogram(obj,size,mul=1,div=1):
    raw=zlib.decompress(base64.b64decode(obj['upper_histogram'],validate=True))
    assert 0<len(raw)<=size*8 and len(raw)%8==0
    count=0;upper=0
    prev=-2**31-1;has_zero=False
    for k,n in struct.iter_unpack('<ii',raw):
        assert k>prev and n>0 and -40000000<k<40000000
        count+=n;upper+=n*exp_up((k*mul+div-1)//div)
        if k==0:has_zero=True
        prev=k
    assert count==size and has_zero
    return Fraction(UNIT,upper)
def sigmoid(x):
    if x>=0:return 1/(1+math.exp(-x))
    y=math.exp(x);return y/(1+y)
def eval_file(p):
    data=json.loads(gzip.decompress(p.read_bytes()))
    assert data['complete'] and len(data['runs'])==data['count']==192
    specs=dict(file=p.parent.name+'/'+p.name,model=data['tag'],host=data['cpu']['model'])
    doc=[];stats=[];certs=[]
    assert len({q['document'] for q in data['runs']})==192
    for q in data['runs']:
        u=q['offers']
        assert len(u)==3 and len(q['pair'])==3
        assert all(w['first']['gap']>=0 and 0<=min(w['p'])<=max(w['p'])<=1 for w in u+q.get('more',[]))
        for r in q['pair']:
            i,j=r['pair']
            l=u[i]['head'][i]-u[i]['head'][j];h=u[j]['head'][j]-u[j]['head'][i]
            assert [l,h]==r['self_gaps'] and abs(sigmoid(l)+sigmoid(h)-r['mass'])<2e-15
        for j,t in enumerate(data['temperatures']):
            lower=sum(x['p'][j] for x in u)
            assert abs(lower-q['mass'][j])<1e-14 and q['causal'][j]<=1+1e-12
            lower16=None
            if 'more' in q:
                assert len(set(z['b'] for z in u+q['more']))==16
                lower16=sum(x['p'][j] for x in u+q['more'])
                assert abs(lower16-q['mass16'][j])<1e-14
            vals=[sigmoid(h['self_gaps'][0]/t)+sigmoid(h['self_gaps'][1]/t) for h in q['pair']]
            doc.append(dict(**specs,document=q['document'],temperature=t,three=lower,causal_three=q['causal'][j],sixteen=lower16,
                            binary_min=min(vals),binary_max=max(vals),binary0=vals[0],binary1=vals[1],binary2=vals[2]))
    for z in data['proofs']:
        r=data['runs'][z['i']]
        assert r['document']==z['document']
        offers=r['offers']+r.get('more',[])
        assert len(offers)==len(z['reversed'])
        for j,t in enumerate(data['temperatures'][:6]):
            mult=1/Fraction(str(t))
            values=[]
            for c,h in zip(offers,z['reversed'][::-1]):
                assert h['hash']==c['first']['hash'] and c['b']==h['b']
                exact=verify_histogram(h,r['size'],mult.numerator,mult.denominator)
                assert float(exact)<=c['p'][j]+1e-12
                values.append(exact)
            for k in sorted({3,len(values)}):
                # Round DOWN the final lower bound to 10^-12 by integer division.
                lower=sum(values[:k])
                pp=lower.numerator*10**12//lower.denominator
                certs.append(dict(**specs,document=r['document'],terms=k,vocab=r['size'],temperature=t,trillionths=pp,
                                  over_one=int(lower>1),over_threshold=int(lower>Fraction(101,100))))
    for t in data['temperatures'][:6]:
        proof=max((v for v in certs if v['temperature']==t),key=lambda v:v['trillionths'])
        print('rational proof T',t,'document',proof['document'],'k',proof['terms'],'floor mass',proof['trillionths'],'/ 10^12')
    for t in data['temperatures']:
        x=[r for r in doc if r['temperature']==t];a=[r['three'] for r in x];b=[r['sixteen'] for r in x if r['sixteen'] is not None]
        row=dict(**specs,temperature=t,n=len(a),above=sum(v>1.01 for v in a),hi=max(a),above1=sum(v>1.000001 for v in a),selected=len(b),
                 ext_above=sum(v>1.01 for v in b),ext_max=max(b) if b else None,
                 min_binary=min(r['binary_min'] for r in x),max_binary=max(r['binary_max'] for r in x),
                 max_causal=max(r['causal_three'] for r in x))
        stats.append(row)
        print(t,'above',row['above'],'max',round(row['hi'],6),'selected',row['ext_above'],round(row['ext_max'] or 0,6),
              'binary',round(row['min_binary'],6),round(row['max_binary'],6))
    return stats,doc,certs
def audit_bounds(files):
    # No output model run is needed to certify low-temperature excess mass from two strict margins.
    rows=[]
    for p in files:
        d=json.loads(gzip.decompress(p.read_bytes()))
        if not d['complete'] or d['start']!=32:continue
        model=d['tag']
        # Deliberately loose upper bound on vocabulary to avoid tokenizer dependence.
        vocab=1<<20
        assert model in ('smol','qwen','medium','qwen3')
        for q in d['runs']:
            g=q['arms']['base']['two'];m={v['candidate']:v for v in g['outputs']}
            for typ,items in [('double',g['fixed'] if len(g['fixed'])>=2 else []),('cycle',g['cycles'][0] if g['cycles'] else [])]:
                if not items:continue
                gap=min(m[j]['gap'] for j in items)
                assert all(m[j]['token'] in items for j in items)
                if gap<=0:continue
                # Choose a reciprocal temperature so every margin exceeds 32*T.
                # exp(32) > 2**40, making each error below 2**-20 per candidate.
                denom=math.ceil(32/Fraction.from_float(gap))
                assert Fraction.from_float(gap)*denom>=32
                rows.append(dict(file=p.parent.name+'/'+p.name,model=model,document=q['document'],type=typ,
                                 margin=gap,T_den=denom,V_bound=vocab))
    return rows
def main(files):
    out=Path('results');out.mkdir(exist_ok=True)
    records=[eval_file(Path(p)) for p in files]
    for name,i in (('summary',0),('documents',1),('certificates',2)):
        dump(out/('dg-'+name+'.csv'),[r for rec in records for r in rec[i]])
    rows=audit_bounds(sorted(Path('data').glob('cz*/cz-*.json.gz')))
    dump(out/'dg-margins.csv',rows)
    print('strict margins',len(rows))
if __name__=='__main__':main(sys.argv[1:] or sorted(Path('data').glob('dg*/dg-*.json.gz')))
