from pathlib import Path
import gzip,json,hashlib
from tokenizers import Tokenizer
def gather():
    d=json.load(gzip.open('data/delocal/de-smol.json.gz'))
    tokraw=Path('cache/cq/smol-tokenizer.json').read_bytes()
    assert hashlib.sha256(tokraw).hexdigest()==d['model']['files']['tokenizer.json'][2]
    t=Tokenizer.from_str(tokraw.decode())
    def txt(ids):return t.decode(ids,skip_special_tokens=True)
    records=[]
    for r in d['runs']:
        valid=[z for z in r['offers'] if z['eligible']]
        if len(valid)<16:continue
        groups={}
        for v in valid:
            seq=[o['token'] for o in v['next']]
            seq=seq[:next((j for j,q in enumerate(seq) if q in d['eos']),len(seq))]
            raw=txt(seq)
            assert hashlib.sha256(raw.encode()).hexdigest()==v['visible'][-1]
            groups.setdefault(raw,[]).append(txt([v['b']]))
        records.append(dict(doc=r['document'],current=txt([r['a']]),replacement=txt([r['r']]),
           ref=txt([z['token'] for z in r['ref']]),eligible=len(valid),groups=groups,
           repeated=[txt([a['b']]) for a in r['checks']]))
    y=sorted(records,key=lambda x:-len(x['groups']))[0]
    assert len(y['groups'])==13
    out=Path('report/branches.json');out.write_text(json.dumps(y,ensure_ascii=False,indent=2)+'\n')
    print(y['doc'],repr(y['current']),repr(y['replacement']),y['eligible'],repr(y['ref']),y['repeated'])
    for k,v in y['groups'].items():print(v,k)
if __name__=='__main__':gather()
