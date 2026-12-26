"""BD uses new documents, not the 128 windows from AW or the wiki/news documents of IFM3."""
from texts import *
import json,sys,hashlib
def digest(a):
    return hashlib.sha256(np.asarray(a,'<i8').tobytes()).hexdigest()
def excluded():
    w=json.load(open('data/hstart/manifest.json'))['input']
    v=json.load(open('ifmtest/confirm-inputs.json'))
    result={}
    for name in ('test','news'):
        old=set(x for key in [name,name+'_extra'] for row in w[key]['clusters'] for x in row)
        old.update(x['row'] for x in v['wiki' if name=='test' else name]['docs'])
        result[name]=sorted(old)
    return result
def documents(tok,name,skip):
    if name=='squad':
        url='https://huggingface.co/datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/validation-00000-of-00001.parquet'
        f=download(url,Path('cache/validation.parquet'))
        chosen={}
        for i,row in enumerate(pq.read_table(f,columns=['title','context']).to_pylist()):
            if row['title'] in chosen:continue
            u=tok.encode(row['context'],add_special_tokens=False).ids
            if len(u)>=128:chosen[row['title']]=(i,u)
        return list(chosen.values())
    rows=[];ids=[];pos=-1
    key={'test':'test','news':'news','tiny':'storytest'}[name]
    docs={}
    for j,s in corpus(key):
        if name=='test':
            if s.strip().startswith('=') and s.strip().endswith('=') and s.count('=')==2:pos=j
            if pos<0:continue
        else:pos=j
        if name=='tiny' and pos<7000:continue
        docs.setdefault(pos,[]).append(s)
    for i,parts in docs.items():
        d=tok.encode(''.join(parts),add_special_tokens=False).ids
        rows.append((i,d))
    bad=set(skip.get(name,[]))
    used=0;ok=[]
    for i,a in rows:
        # Keep the first 55k token-equivalents of WikiText and AG News out as a buffer
        # for early chronological pilots and the short AF measurements.
        good=i not in bad and (name=='tiny' or used>55000)
        if good:ok.append((i,a))
        used+=len(a)
    return ok
def choose(tok,name,skip,T=128,N=24):
    g=documents(tok,name,skip)
    rng=np.random.default_rng({'test':86329,'news':31923,'tiny':23993,'squad':328291}[name])
    ready=[(i,x) for i,x in g if len(x)>=T]
    print('eligible',name,len(g),len(ready),T,flush=True)
    windows=[];meta=[];done=set()
    for j in rng.permutation(len(ready)):
        i,x=ready[j];start=int(rng.integers(len(x)-T+1))
        v=x[start:start+T]
        identity=digest(v)
        if identity in done:continue
        done.add(identity)
        windows.append(v);meta.append(dict(row=i,start=start,total=len(x)))
        if len(meta)==N:break
    return np.asarray(windows,dtype='int64'),meta
def plan(dest):
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    skip=excluded();out={'skip':skip}
    for name in ['news','test','tiny','squad']:
        u,rows=choose(tok,name,skip)
        out[name]=dict(shape=list(u.shape),hash=digest(u),rows=rows)
        print(name,u.shape,out[name]['hash'],flush=True)
    if all(out[k]['shape']==[24,128] for k in ('news','squad','tiny')):
        Path(dest).mkdir(exist_ok=True,parents=True)
        Path(dest,'new.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':plan('reports/native/knob-depth')
