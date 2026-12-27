"""Reconstruct probabilities of every separating event without NumPy, ONNX or original text.
The sufficient statistics are the three-by-three submatrix and the mass of each
event under each row. Saved masks make exact recomputation with the model possible.
"""
import base64,zlib,hashlib,math,random,json,gzip,sys
from pathlib import Path
from statistics import median,mean
from fractions import Fraction as F
from intsafe.consistency_eval import dump,interval
def event(mask,arm,row):
    q=list(map(F,row['q']));ids=row['offered']
    v=row['vocab']
    raw=zlib.decompress(base64.b64decode(mask['bits'],validate=True))
    assert len(raw)==(v+7)//8 and int.from_bytes(raw,'little').bit_count()==mask['size']
    assert hashlib.sha256(raw).hexdigest()==mask['digest']
    e=[raw[i//8]>>(i%8)&1 for i in ids]
    assert e==mask['inside']
    mass=F(0);direct=F(0)
    for i,vector in enumerate(arm['K']):
        overlap=[min(p,F(t)) for p,t in zip(q,vector)]
        total=sum(overlap)
        numerator=F(mask['K'][i])-sum(t*r for t,r in zip(overlap,e))
        denominator=1-total
        assert numerator>=-1e-11 and denominator>=-1e-11 and numerator<=denominator+1e-11
        if q[i]>overlap[i]:
            assert denominator>0
            mass+=(q[i]-overlap[i])*numerator/denominator
        direct+=overlap[i]*e[i]
    mass+=direct
    assert abs(float(mass)-mask['R'])<1e-10
    return float(mass),float(direct)
def parse(path):
    d=json.loads(gzip.decompress(path.read_bytes()))
    assert d['complete'] and d['precise'] and d['start']==352 and len(d['runs'])==d['count']==96
    assert d['tag']=='medium' and d['proposal']['files']['tokenizer.json'][1:]==d['model']['files']['tokenizer.json'][1:]
    assert len(set(q['document'] for q in d['runs']))==96
    common=dict(file=path.parent.name+'/'+path.name,host=d['cpu']['model'],target=d['tag'],version=d['version'])
    docs=[];stats=[];evs=[]
    for i,row in enumerate(d['runs']):
        idx=row['offered'];w=row['q']
        assert len(w)==len(set(idx))==3 and abs(sum(w)-1)<1e-12
        z=row['draft_logits'];p=[math.exp(t-max(z)) for t in z]
        assert max(abs(u/sum(p)-j) for u,j in zip(p,w))<1e-12
        assert idx[0]==row['draft']['token'] or row['draft']['gap']==0
        assert row['arms']['base']['p']==row['arms']['aligned']['p']
        for arm,q in row['arms'].items():
            if i<2:assert q['repeated']
            key=dict(**common,arm=arm,document=row['document'])
            assert q['drift']==(len(set(q['hashes']))>1)
            assert q['step_equal']==sum(t==row['step']['hash'] for t in q['hashes'])
            assert q['reference']<1e-11
            assert abs(sum(min(a,b) for a,b in zip(w,q['p']))-q['nominal'])<1e-12
            assert abs(sum(min(a,b[j]) for j,(a,b) in enumerate(zip(w,q['K'])))-q['acceptance'])<1e-12
            assert abs(sum(map(min,w,q['epsilon']))-q['upper'])<1e-12
            assert -1e-11<=q['tv']<=q['upper']+1e-11
            assert abs(q['epsilon'][0]-q['vs_greedy'])<=q['tv']+1e-11
            # The search yields a feasible mixture, not necessarily a better one than q or p.
            assert q['hull']['lower']<=q['mixture']+1e-10
            assert q['hullplus']['lower']<=min(q['mixture'],q['tv'])+1e-10
            for name,m in q['masks'].items():
                R,acc=event(m,q,row)
                lo3=R-max(m['K']);lo4=R-max(m['K']+[m['p']])
                if name=='serial':assert abs(q['tv']-(R-m['p']))<1e-10
                if name=='greedy':assert abs(q['vs_greedy']-(R-m['K'][0]))<1e-10
                if name in ('hull','hullplus'):
                    x=q[name];upper=x['upper']
                    assert abs(x['lower']-(lo3 if name=='hull' else lo4))<1e-10
                    assert x['lower']<=upper+1e-10 and abs(sum(x['mix'])-1)<1e-12 and min(x['mix'])>=0
                evs.append(dict(**key,event=name,count=m['size'],R=R,K0=m['K'][0],K1=m['K'][1],K2=m['K'][2],
                    accepted=acc,correction=R-acc,p=m['p'],lo3=lo3,lo4=lo4,inside='|'.join(map(str,m['inside'])),digest=m['digest']))
            docs.append(dict(**key,**{k:q[k] for k in ('tv','vs_greedy','mixture','upper','nominal','acceptance','step_equal')},
                max_row=max(q['epsilon']),hull=max(0,q['hull']['lower']),hullplus=max(0,q['hullplus']['lower']),
                hull_ub=min(q['hull']['upper'],q['mixture']),hullplus_ub=min(q['hullplus']['upper'],q['hull']['upper'],q['mixture'],q['tv']),special=int(row['special'])))
    for arm in ['base','aligned']:
        group=[r for r in docs if r['arm']==arm]
        n=len(group)
        def vals(k):return [r[k] for r in group]
        rng=random.Random(606902)
        boots=sorted(median(rng.choices(vals('tv'),k=n)) for _ in range(5000))
        result=dict(**common,arm=arm,n=n,special=sum(vals('special')),identical=sum(vals('step_equal')),
                    median_low=boots[124],median_high=boots[4874],
                    amplified=sum(r['tv']>r['max_row']+1e-9 for r in group),
                    smaller=sum(r['acceptance']<r['nominal']-1e-10 for r in group))
        for k in 'tv vs_greedy mixture upper nominal acceptance max_row hull hullplus hull_ub hullplus_ub'.split():
            v=vals(k);t=sum(a>.01 for a in v)
            for s,x in (('median',median(v)),('mean',mean(v)),('max',max(v)),('above',t),('ci',interval(t,n))):
                result[k+'_'+s]=x
        result.update(tv_doc=group[vals('tv').index(max(vals('tv')))]['document'],
                      hull_doc=group[vals('hull').index(max(vals('hull')))]['document'])
        stats.append(result)
        print(arm,'n',n,'median TV %.7f [%.7f, %.7f]'%(result['tv_median'],boots[124],boots[4874]),'max',result['tv_max'],'at',result['tv_doc'])
        print('hull/plus > 1pp',result['hull_above'],result['hullplus_above'],'max',result['hull_max'],'at',result['hull_doc'],
            'amplified',result['amplified'],'matched',result['identical'],'of',3*n)
        print('mean acceptance actual/nominal',result['acceptance_mean'],result['nominal_mean'])
    return docs,stats,evs
def main(files):
    out=Path('results');out.mkdir(exist_ok=True)
    records=[parse(Path(p)) for p in files]
    for name,i in (('documents',0),('summary',1),('events',2)):
        dump(out/('dh-'+name+'.csv'),[r for rec in records for r in rec[i]])
if __name__=='__main__':main(sys.argv[1:] or sorted(Path('data').glob('dh*/dh-*.json.gz')))
