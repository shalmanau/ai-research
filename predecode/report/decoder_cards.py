"""Build the interactive examples from the same raw traces as the numeric tables.
Refresh the tiny ID-to-token dictionary once with 'python report/decoder_cards.py'
if new audited runs are added. It contains only model-generated continuations.
"""
from pathlib import Path
import gzip,json,hashlib,sys
NAMES={'smol':'SmolLM2‑135M','qwen':'Qwen2.5‑0.5B','medium':'SmolLM2‑360M','qwen3':'Qwen3‑0.6B'}
def gather(refresh=False):
    v=Path('report/decoder_words.json')
    words=json.loads(v.read_text()) if v.is_file() else {}
    output=[];witnesses=[]
    seen=set()
    for study in ('db','cz'):
        files=list(Path('data').glob('*/'+study+'-*.json.gz'))
        files.sort(key=lambda t:(not t.parent.name.endswith('local'),'smol' not in t.name,t.name,str(t)))
        for path in files:
            if '-pilot' in path.name or not (path.parent.name.startswith(study) or path.parent.name=='dbverify'):continue
            d=json.loads(gzip.decompress(path.read_bytes()))
            if not d['complete']:continue
            tag=d['tag']
            def host(d):return 'EPYC' if 'AMD' in d['cpu']['model'] else 'Xeon'
            key=(study,tag,host(d))
            if key in seen:continue
            seen.add(key)
            title=NAMES[tag]+' · '+host(d)
            if refresh:
                from tokenizers import Tokenizer
                a=Path('cache/cq')/(tag+'-tokenizer.json')
                url,n,h=d['model']['files']['tokenizer.json']
                if a.exists():b=a.read_bytes()
                else:
                    import urllib.request
                    b=urllib.request.urlopen(url,timeout=60).read()
                assert hashlib.sha256(b).hexdigest()==h and len(b)==n
                tok=Tokenizer.from_str(b.decode())
            def word(i):
                if refresh:words.setdefault(tag,{})[str(i)]=tok.decode([i],skip_special_tokens=False)
                return words[tag][str(i)]
            if study=='db':
                counts={k:[sum(q['arms'][k]['eligible'] for q in d['runs']),
                           sum(bool(q['arms'][k]['retained']['changed']) for q in d['runs']),
                           sum(bool(q['arms'][k].get('changed')) for q in d['runs'])] for k in ('base','local')}
                cases=[]
                for row in d['runs']:
                    p=row['arms']['base'];q=row['arms']['local']
                    if not (p.get('changed') and q['eligible']):continue
                    assert q['retained']['changed']==0 and not q['changed']
                    assert p['reversed']['kv']==[u['kv'] for u in p['trials'][::-1]]
                    def arm(a):
                        w=a['steps']
                        return dict(kv=[u['kv'] for u in a['trials']],gap=[u['pred']['gap'] for u in a['trials']],
                                    cells=a['retained']['changed'],first=a['retained']['first'],
                                    later=[[word(t[b]['token']) for t in w] for b in ('left','right')],
                                    diff=[t[b]['gap'] for t in [w[-1]] for b in ('left','right')],
                                    reset=[u['hash'] for u in a['reset']])
                    c=dict(id=row['document'],state=row['digest'],ids=[row[k] for k in 'arbc'],names=row['names'],
                           observed=arm(p),local=arm(q))
                    assert all(c['observed']['later'][i]==p['words'][:-1]+[y] for i,y in enumerate([p['words'][-1],p['other']]))
                    cases.append(c)
                if cases:output.append(dict(title=title,file=str(path),count=len(d['runs']),stats=counts,items=cases))
            else:
                for r in d['runs']:
                    p=r['arms']['base']['two'];q=r['arms']['local']['two']
                    cycle=p['cycles'];double=len(p['fixed'])>=2
                    if not (double or cycle):continue
                    assert p['repeated'] and len({u['hash'] for u in q['outputs']})==1
                    name=('Два ответа' if double else 'Цикл')+' · '+title
                    extract=lambda z:[[x['token'],x['gap']] for x in z['outputs']]
                    members=p['fixed'] if double else cycle[0]
                    first=r['candidates'].index(members[0])
                    witnesses.append(dict(id=r['document'],title=name,ids=r['candidates'],names=r['names'],
                                          first=first,base=extract(p),local=extract(q)))
    def order(w):
        return ({('Qwen',135):0,('Smol',2085):1}.get(('Qwen' if 'Qwen' in w['title'] else 'Smol',w['id']),2),
                'Xeon' in w['title'],w['id'])
    witnesses.sort(key=order)
    if refresh:v.write_text(json.dumps(words,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    return output,witnesses
if __name__=='__main__':
    d,c=gather(True)
    print([(a['title'],len(a['items']),a['stats']) for a in d],len(c))
