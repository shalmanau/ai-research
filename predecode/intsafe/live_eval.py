"""Independent replay of all accept, bonus, crop and next-step decisions in DJ."""
from pathlib import Path
import math,sys,statistics as S,random,json,gzip
from collections import Counter
from intsafe.consistency_eval import dump,interval,pair
def flatten(rec,k):
    return [t for it in rec['steps'] for t in it[k]]
def validate(rec,first,eos,count,serial):
    ids=rec['ids']
    assert len(ids)==count and ids==flatten(rec,'ids')
    assert all(len(q)==64 for k in ('logits','kv') for q in flatten(rec,k))
    assert rec['natural']==next((j+1 for j,t in enumerate(ids) if t in eos),count)
    p=0;ok=0;typ=[];kept=0
    for s in rec['steps']:
        assert s['at']==p and s['start']==(ids[p-1] if p else first)
        assert len(s['ids'])==len(s['kv'])==len(s['logits']) in (1,2)
        if serial:assert s['b'] is None and not s['keep'] and s['guess'] is None
        else:assert isinstance(s['b'],int) and len(s['guess'])==64
        accept=not serial and s['b']==ids[p]
        assert s['keep']==(accept and p+1<count)
        ok+=accept;kept+=s['keep']
        assert len(s['ids'])==1+s['keep']
        typ.append('step' if serial else 'accept' if accept else 'reject')
        if s['keep']:typ.append('bonus')
        p+=len(s['ids'])
    assert count==len(typ)==p==len(rec['steps'])+kept
    assert len(rec['draft'])==(0 if serial else count-int(rec['steps'][-1]['keep']))
    assert abs(sum(rec['draft'])-rec['small'])<1e-10
    assert abs(sum(s['seconds'] for s in rec['steps'])-rec['main'])<1e-10
    assert abs(rec['time']-rec['main']-rec['small'])<1e-10
    return ok,kept,typ
def boot(seq,tag):
    g=random.Random(92173)
    domains=sorted(set(r['domain'] for r in seq))
    strata=[[w for w in seq if w['domain']==q] for q in domains]
    out=[]
    for _ in range(5000):
        s=[x for w in strata for x in g.choices(w,k=len(w))]
        out.append(sum(r[tag] for r in s)/sum(r[tag+'_arm'] for r in s))
    out.sort()
    return out[124],out[4874]
def audit(files):
    out=Path('results');out.mkdir(exist_ok=True)
    stats=[];docs=[];seen=set();trace=set()
    old=Path('data/dflocal/df-smol.json.gz')
    if old.exists():trace={q['prompt_sha'] for q in json.load(gzip.open(old))['runs']}
    for p in files:
        p=Path(p);d=json.load(gzip.open(p));assert d['complete'] and d['precise'] and d['limit']==16 and len(d['runs'])==d['count']
        assert d['model']['files']['tokenizer.json'][1:]==d['proposal']['files']['tokenizer.json'][1:]
        meta=dict(file=p.name,host=d['cpu']['model'],version=d['version'],threads=d['threads'],aligned=d['aligned'])
        for r in d['runs']:
            k=r['prompt_sha'];assert k not in seen|trace and 24<=r['order']<48
            seen.add(k);g=r['arms'];x=g['serial']
            assert sorted(r['plan'])==sorted(g)==['aligned','base','serial']
            assert g['aligned']['steps'][0]['guess']==g['base']['steps'][0]['guess']
            for name,a in g.items():
                ok,kept,types=validate(a,r['first'],d['eos'],16,name=='serial')
                i=next((k for k,(u,v) in enumerate(zip(a['ids'],x['ids'])) if u!=v),None)
                diff=int(i is not None)
                natural=int(a['ids'][:a['natural']]!=x['ids'][:x['natural']])
                show=int(a['text']!=x['text'])
                assert show<=natural<=diff
                def wrong(k):return sum(u!=v for u,v in zip(flatten(a,k),flatten(x,k)))
                early_stop=int(r['first'] in d['eos'])
                docs.append(dict(**meta,index=r['index'],domain=r['domain'],order=r['order'],length=r['length'],arm=name,
                    diff=diff,natural=natural*(1-early_stop),visible=show*(1-early_stop),early_stop=early_stop,endstep=a['natural'],
                    stage=types[i] if diff else '',first=i+1 if diff else 0,calls=len(a['steps']),aux=len(a['draft']),accepted=ok,
                    rejected=len(a['steps'])-ok if name!='serial' else 0,kept=kept,
                    logits=wrong('logits'),kv=wrong('kv'),main=a['main'],small=a['small'],
                    decode=x['time'],decode_arm=a['time'],total=x['time']+r['prefill'],
                    total_arm=a['time']+r['prefill']+(r['extra'] if name!='serial' else 0)))
    assert len(seen)==96 and len(docs)==288 and len({r['aligned'] for r in docs})==1
    assert len(set((r['domain'],r['order']) for r in docs))==96
    for name in ['base','aligned','serial']:
        allrows=[q for q in docs if q['arm']==name]
        for domain in ['all']+sorted(set(r['domain'] for r in allrows)):
            w=[q for q in allrows if domain=='all' or q['domain']==domain]
            n=len(w);assert n==(96 if domain=='all' else 24)
            def total(k):return sum(r[k] for r in w)
            e=dict(arm=name,domain=domain,n=n,**{k:total(k) for k in (
                'diff','natural','visible','early_stop','calls','aux','accepted','rejected','kept','logits','kv',
                'main','small','decode','decode_arm','total','total_arm')})
            for k in ['diff','natural','visible']:e[k+'_ci']=interval(e[k],n)
            for k in ['decode','total']:
                e[k+'_ratio']=total(k)/total(k+'_arm')
                if domain=='all':e[k+'_lo'],e[k+'_hi']=boot(w,k)
            for k in ['reject','accept','bonus']:e['first_'+k]=sum(r['stage']==k for r in w)
            stats.append(e)
            if domain=='all':
                print(name,'different/natural/visible',e['diff'],e['natural'],e['visible'],'n',n,'visible CI',e['visible_ci'],
                    'target and draft calls',e['calls'],e['aux'],'logit/KV unequal',e['logits'],e['kv'],
                    'seconds incl both prefills %.3f ratio %.3f [%.3f %.3f]'%(e['total_arm'],e['total_ratio'],e['total_lo'],e['total_hi']))
    dump(out/'dj-documents.csv',docs);dump(out/'dj-summary.csv',stats)
if __name__=='__main__':audit(sys.argv[1:] or sorted(Path('data').glob('dj*/dj-*.json.gz')))
