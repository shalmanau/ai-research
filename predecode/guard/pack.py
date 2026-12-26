"""Local binary cache of integer token streams. Only receipts and aggregate statistics leave the cache."""
from guard.data import *
import struct
def digest(b):return hashlib.sha256(b).hexdigest()
def pairs(part):
    for tag,s,n in files(part):
        pp=get(tag,s,n)
        if part=='alt':
            with pp.open() as f:
                for i,line in enumerate(f):
                    r=json.loads(line)
                    yield tag,f'Ollama/{tag}/{i}',r['prompt'],r['resp']
        else:
            keys=['input_ids','loss_mask','primary_id','prompt_length','seq_len','role']
            for batch in pq.ParquetFile(pp).iter_batches(batch_size=64,columns=keys,use_threads=False):
                for r in batch.to_pylist():
                    if r['role']!='bank':continue
                    p=r['prompt_length'];a=r['input_ids'];mask=r['loss_mask']
                    assert len(mask)==len(a)==r['seq_len'] and not any(mask[:p]) and all(mask[p:]) and 0<p<len(a)
                    yield tag,r['primary_id'],a[:p],a[p:]
def cache(part,exclude=None):
    if exclude is None:exclude=[set(),set(),set()]
    fileset=CACHE/(part+'.bin')
    out=Counter();rejected=Counter();ids=[]
    t=time.monotonic()
    with fileset.with_suffix('.partial').open('wb') as f:
        for tag,i,p,r in pairs(part):
            a=np.asarray(p,dtype='<i4');b=np.asarray(r,dtype='<i4')
            assert len(a)>0 and len(b)>0 and a.min()>=0 and b.min()>=0 and max(a.max(),b.max())<1000000
            keys=(digest(str(i).encode()),digest(a.tobytes()),digest(b.tobytes()))
            if any(k in s for k,s in zip(keys,exclude)):
                rejected[tag]+=1
                continue
            for k,s in zip(keys,exclude):s.add(k)
            out[tag]+=1;out[tag+'-tokens']+=len(b)
            f.write(struct.pack('<IIIQ',TAGS.index(tag),len(a),len(b),int(keys[1][:16],16)))
            f.write(a.tobytes());f.write(b.tobytes())
            ids.append(keys)
    fileset.with_suffix('.partial').replace(fileset)
    (CACHE/(part+'-ids.json')).write_text(json.dumps(ids))
    rec=dict(counts=dict(out),rejected=dict(rejected),file=fileset.name,sha256=checksum(fileset))
    print(part,rec,'seconds',round(time.monotonic()-t,1),flush=True)
    file=Path('guard/cache-'+part+'.json')
    if file.exists():assert rec==json.loads(file.read_text())
    else:file.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
def pack(parts):
    prior=[]
    for part in ('bank','dev','held','alt'):
        if part in parts:
            exclude=[set(),set(),set()]
            for other in prior:
                for row in json.loads((CACHE/(other+'-ids.json')).read_text()):
                    for x,s in zip(row,exclude):s.add(x)
            cache(part,exclude)
        prior.append(part)
if __name__=='__main__':pack(sys.argv[1:])
