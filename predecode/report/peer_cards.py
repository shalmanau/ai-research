"""Freeze short, model-generated outputs only. Excludes the original corpus."""
import json,gzip,hashlib
from pathlib import Path
from tokenizers import Tokenizer
def sha(x):return hashlib.sha256(x).hexdigest()
def deck(tag,root):
    f=Path('data/dllocal/dl-'+tag+'.json.gz')
    data=json.load(gzip.open(f));assert data['complete']
    tb=(root/(tag+'-tokenizer.json')).read_bytes()
    assert data['model']['files']['tokenizer.json'][-1]==sha(tb)
    tok=Tokenizer.from_str(tb.decode())
    docs={};groups={};arms=['serial','base','base2','fixed','fixed2']
    for k in arms:
        table={};peers={}
        for r in data['runs']:
            a=r['arms'][k]['docs']
            ids=[x['document'] for x in a]
            for j,x in enumerate(a):
                i=x['document']
                assert i not in table
                out=tok.decode(x['words'][:x['stop']],skip_special_tokens=True)
                assert sha(out.encode())==x['visible']
                table[i]=(out,x,j)
                peers[i]=ids
        docs[k]=table
        groups[k]=peers
    cases=[]
    for i in sorted(docs['serial']):
        single=docs['serial'][i][1]
        assert all(d[i][2]==docs['serial'][i][2] and d[i][1]['ids_digest']==single['ids_digest'] for d in docs.values())
        assert set(groups['base'][i]).intersection(groups['base2'][i])=={i}
        text=[docs[k][i][0] for k in arms]
        def step(k,key):
            l=docs[k][i][1][key]
            return next((j+1 for j,(x,y) in enumerate(zip(l,single[key])) if x!=y),0)
        diffs=[[step(k,key) for key in ('words','logits','kv')] for k in arms]
        cases.append(dict(id=i,slot=docs['serial'][i][2],peers=[groups[k][i] for k in ['base','base2']],text=text,diff=diffs))
    print(tag,len(cases),'rotation',*[sum(r['text'][j]!=r['text'][j+1] for r in cases) for j in (1,3)])
    return dict(tag=tag,label='SmolLM2‑135M' if tag=='smol' else 'Qwen2.5‑0.5B',limit=data['limit'],
        n=data['n'],trace=sha(f.read_bytes()),default=7 if tag=='smol' else 1243,cases=cases)
if __name__=='__main__':
    import sys
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'cache/cq')
    cards=[deck(t,root) for t in ('smol','qwen')]
    Path('report/peers.json').write_text(json.dumps(cards,separators=(',',':'),ensure_ascii=False)+'\n')
