"""BI. Independently selected new stories, plus transfer to news. Only IDs of records and hashes archived."""
from pathlib import Path
import numpy as np,sys,json,hashlib
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).absolute().parents[1]/'native'))
from texts import data,stories,sha
from pyarrow import parquet
def select(tag):
    n={'story':128,'news':64}[tag]
    p=stories() if tag=='story' else data('news')
    s=parquet.ParquetFile(p).read(columns=['text'])['text'].to_pylist()
    tok=Tokenizer.from_file('budget/stories4096.json')
    blocked=set();ids=[];pos=[];rejected=[]
    start=12000 if tag=='story' else 5000
    size=1 if tag=='story' else 4
    for j in range(0,len(s)-size+1,size):
        text='\n'.join(q.strip() for q in s[j:j+size] if q and q.strip())
        if not text:continue
        row=tok.encode(text,add_special_tokens=False).ids[:129]
        if len(row)<129 or 1 in row:
            if j>=start:rejected.append([j,'short' if len(row)<129 else 'unk'])
            continue
        key=bytes(np.array(row,'<u2'))
        if j>=start:
            if key in blocked:
                rejected.append([j,'duplicate'])
            else:
                ids.append(row);pos.append(j)
        blocked.add(key)
        if len(ids)==n:break
    z=np.array(ids,dtype='<u2')
    assert z.shape==(n,129) and len(set(pos))==n
    info=dict(domain=tag,path=p.name,sha=sha(p),texts=pos,group_size=size,skipped=rejected,
              inputs=hashlib.sha256(z.tobytes()).hexdigest(),tokenizer=sha(Path('budget/stories4096.json')))
    return z,info
def get(tag):
    p=Path('reports/budget/elastic')/f'{tag}.json'
    f=Path('cache/budget')/f'bi-{tag}.npy'
    if p.exists() and f.exists():
        z=np.load(f);info=json.loads(p.read_text())
        assert hashlib.sha256(z.tobytes()).hexdigest()==info['inputs']
        return z,info
    p.parent.mkdir(parents=True,exist_ok=True);f.parent.mkdir(exist_ok=True,parents=True)
    z,info=select(tag)
    if p.exists():assert info==json.loads(p.read_text())
    else:p.write_text(json.dumps(info,indent=2))
    np.save(f,z)
    return z,info
if __name__=='__main__':
    for tag in ['story','news']:
        x,y=get(tag)
        print(tag,x.shape,y['texts'][0],y['texts'][-1],len(y['skipped']),y['inputs'],flush=True)
