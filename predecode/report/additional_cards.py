"""Assemble the probability panels, excluding source text and model weights."""
import json,gzip,math,csv
from pathlib import Path
from report.decoder_cards import NAMES
def table(path):return list(csv.DictReader(Path(path).open()))
def read(path):return json.load(gzip.open(path))
def masses():
    cert=table('results/dg-certificates.csv')
    rows=[]
    for p in sorted(Path('report').glob('reference-*.json')):
        refs=json.loads(p.read_text());tag=refs[0]['tag']
        dg=read('data/dglocal/dg-'+tag+'.json.gz')
        cz=read('data/czlocal/cz-'+tag+'.json.gz')
        assert dg['complete']
        for q in refs:
            i=next(j for j,r in enumerate(dg['runs']) if q['id']==r['document'])
            d=dg['runs'][i]
            assert cz['runs'][i]['serial'][0]['hash']==q['sha']
            assert q['ids']==[x['b'] for x in d['offers']+d.get('more',[])]
            n=len(q['ids']);temp=dg['temperatures'][:6]
            for a in range(len(temp)):assert abs(sum(y[a] for y in q['p'][:3])-d['causal'][a])<1e-12
            ci=[v for v in cert if v['model']==tag and int(v['document'])==q['id']]
            if not ci:continue
            def values(k):
                return [int(next(w['trillionths'] for w in ci if int(w['terms'])==k and float(w['temperature'])==t)) for t in temp]
            out=dict(**q,T=temp,lower3=values(3),lower=values(n),size=d['size'],label=NAMES[tag],
                     scores=[x['p'][:6] for x in d['offers']+d.get('more',[])])
            for j in range(len(temp)):
                assert 0<sum(a[j] for a in out['p'])<=1+1e-12
                assert sum(a[j] for a in out['scores'])+1e-12>=out['lower'][j]/1e12
            rows.append(out)
    order={('smol',674):0,('smol',2569):1,('smol',2961):2}
    rows.sort(key=lambda x:(order.get((x['tag'],x['id']),3),-x['lower'][0]))
    assert rows[0]['id']==674 and rows[1]['id']==2569
    return rows

def sampling():
    path=Path('data/dhlocal/dh-medium.json.gz')
    if not path.exists():return None
    d=read(path)
    if not d['complete']:return None
    assert len(d['runs'])==96
    out=[]
    for s in d['runs']:
        b=s['arms']['base'];a=s['arms']['aligned'];ev=b['masks']['hullplus']
        assert a['step_equal']==3 and a['tv']<1e-10
        out.append(dict(id=s['document'],ids=s['offered'],q=s['q'],p=b['p'],K=b['K'],tv=b['tv'],
                 mask=ev['inside'],size=ev['size'],total=s['vocab'],R=ev['R'],Kmass=ev['K'],pmass=ev['p'],
                 three=1-b['masks']['outside']['R'],lower=b['hullplus']['lower'],margin=b['hull']['lower'],digest=ev['digest']))
    out.sort(key=lambda a:-a['lower'])
    assert out[0]['id']==2013 and out[0]['ids']==[282,288,346]
    return out
def replay():
    path=Path('data/dflocal/df-smol.json.gz')
    if not path.exists():return None
    d=read(path)
    if not d['complete']:return None
    stats=[r for r in table('results/df-summary.csv') if r['domain']=='all']
    out=[]
    groups=['base','local','aligned']
    for r in d['runs']:
        x=dict(domain=dict(arc='ARC‑Easy',gsm='GSM8K',mbpp='MBPP',human='HumanEval')[r['domain']],
               i=r['index'],n=r['length'],rows=[],count=0,live=0)
        ended=r['first'] in d['eos']
        for b in r['blocks']:
            for j,s in enumerate(b['serial']):
                a=s['logprob']
                values=[b['arms'][k]['cells'][j] for k in groups]
                ratios=[math.exp(t['logprob']-a) for t in values]
                assert ratios[2]==1
                if not ended:x['live']+=1
                ended=ended or s['observed'] in d['eos']
                x['count']+=not .8<=ratios[0]<=1.2
                x['rows'].append([s['observed'],a,ratios,[int(t['token']!=s['token']) for t in values]])
        out.append(x)
    assert len(out)==96 and all(len(r['rows'])==32 for r in out)
    for k,t in enumerate(groups):
        row=next(z for z in stats if z['arm']==t)
        assert int(row['outside'])==sum(not .8<=a[2][k]<=1.2 for r in out for a in r['rows'])
        assert int(row['flips'])==sum(a[3][k] for r in out for a in r['rows'])
    return sorted(out,key=lambda x:(-x['count'],x['domain'],x['i']))
def add(data):
    data.update(branches=json.loads(Path('report/branches.json').read_text()),mass=masses(),sampling=sampling(),replay=replay())
