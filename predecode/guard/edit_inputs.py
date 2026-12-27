"""CQ. Cache only the two public, fixed and checksummed prediction files. Treat code as inert text."""
from pathlib import Path
import hashlib,json,requests,itertools,struct,sys,collections,os
SOURCES={
 'cie':('WhyDoYouCare/CanItEditPredictions','948196786bf52d272e4b0a4b3b09bf338a317940','canitedit.jsonl',13298206,'c8aca24b90b478af3c7137ad42229061d75b4a0acf9ec22b1d454a4959c73609'),
 'hef':('WhyDoYouCare/HumanEvalFixPredictions','7b3941e2196a1eaf97977e2584598db3d8f0ebb1','human_eval_fix.jsonl',42127090,'d7362d8c004ed1fc46ebcd18393018b166d2333045d302cf40ccb4272a63ac27'),
 'orig':('nuprl/CanItEdit','3c07f38b1f9385f3214fcea94d4664c79df0d36a','data/test-00000-of-00001.parquet',250477,'9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222')}
ROOT=Path(os.environ.get('CQ_CACHE','cache/cq'))
def sha(b):return hashlib.sha256(b).hexdigest()
def receive(name):
    origin,rev,leaf,size,dig=SOURCES[name]
    file=ROOT/leaf
    file.parent.mkdir(exist_ok=True,parents=True)
    if not file.exists():
        r=requests.get(f'https://huggingface.co/datasets/{origin}/resolve/{rev}/{leaf}',timeout=120)
        r.raise_for_status()
        assert len(r.content)==size and sha(r.content)==dig
        file.write_bytes(r.content)
    assert file.stat().st_size==size and sha(file.read_bytes())==dig
    return file
def rows(name):
    with receive(name).open() as f:
        for i,s in enumerate(f):
            yield i,json.loads(s)
def inspect():
    for key in ['cie','hef']:
        i,item=next(rows(key))
        print(key,tuple(item),tuple(item.get('metadata',{})),flush=True)
        for k,v in item.get('metadata',{}).items():
            if k in ('model','model_name','language','task_id','instruction_type','id','sample_index') and len(str(v))<70:print(k,v)
        print('samples',sum(1 for _ in rows(key)),flush=True)
    import pyarrow.parquet as pq
    t=pq.read_table(receive('orig'),use_threads=False)
    print(t.column_names,len(t),flush=True)

def tokfile():
    from tokenizers import Tokenizer
    name='tokenizer.json'
    path=Path('cache/Qwen2.5-0.5B-Instruct')/name
    if not path.exists():
        path=ROOT/name
        if not path.exists():
            url='https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/'+name
            r=requests.get(url,timeout=60)
            r.raise_for_status()
            path.parent.mkdir(exist_ok=True,parents=True);path.write_bytes(r.content)
    assert sha(path.read_bytes())=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    t=Tokenizer.from_file(str(path));t.no_padding();t.no_truncation()
    return t
def dev(name,u):
    n=dict(cie=21,hef=32)[name]
    return set(sorted(u,key=lambda s:sha(str(s).encode()))[:n])
def group(meta):
    return int(meta['dataset_sample'].rsplit('/',1)[-1])
def pack(name):
    import csv
    import numpy as np
    from functools import lru_cache
    token=tokfile()
    @lru_cache(maxsize=256)
    def encode(s):return token.encode(s,add_special_tokens=False).ids
    tasks={group(r['metadata']) for i,r in rows(name)}
    train=dev(name,tasks)
    assert len(tasks)==dict(cie=105,hef=164)[name]
    sources={sha(r['source'].encode()) for _,r in rows(name) if group(r['metadata']) in train}
    allinfo=[];counts=collections.Counter()
    out={part:(ROOT/f'{name}-{part}.bin').open('wb') for part in ('dev','held')}
    seen=set()
    for i,r in rows(name):
        h=r['metadata'];g=group(h)
        part='dev' if g in train else 'held'
        source=r['source'];target=r['prediction'] or ''
        sig=sha(source.encode());sigout=sha(target.encode())
        if part=='held' and sig in sources:
            counts['source_overlap']+=1
            continue
        model=h['preds_path'].split('/')[-1].split('.run_')[0]
        x=encode(source);y=encode(target)
        assert len(x)
        ident=(g,h['language'],sig,sigout)
        duplicate=int(ident in seen);seen.add(ident)
        info=dict(id=i,dataset=name,split=part,group=g,model=model,language=h['language'],p=len(x),n=len(y),dup=duplicate)
        allinfo.append(info)
        counts[part]+=1
        if len(y)==0:
            counts['empty-'+part]+=1
            continue
        assert max(x+y)<262143
        out[part].write(struct.pack('<IIIQ',int(name=='hef'),len(x),len(y),i))
        out[part].write(np.asarray(x+y,dtype='<u4').tobytes())
        counts['tokens-'+part]+=len(y)
        counts['work-'+part]+=len(y)*len(x)
    for v in out.values():v.close()
    with (ROOT/f'{name}-rows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=allinfo[0]);writer.writeheader();writer.writerows(allinfo)
    print(name,len(tasks),len(train),sorted(train),dict(counts),flush=True)
    for part in out:
        file=ROOT/f'{name}-{part}.bin'
        print(file,file.stat().st_size,sha(file.read_bytes()),flush=True)
def folds(name):
    import csv
    with (ROOT/f'{name}-rows.csv').open() as meta:
        data=list(csv.DictReader(meta))
    for part in ('dev','held'):
        with (ROOT/f'{name}-{part}.groups').open('w') as f:
            for r in data:
                if int(r['n']) and r['split']==part:print(int(r['id']),int(r['group'])%2,file=f)
if __name__=='__main__':
    for name in (sys.argv[1:] or ['cie','hef']):pack(name);folds(name)
