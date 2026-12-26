"""Fixed full-length transfer samples. No raw target text in outputs."""
from texts import *
import hashlib,json
def digest(a):
    return hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest()
def documents(tag):
    base='https://huggingface.co/datasets/'
    if tag=='pg':
        path=Path('../deeper/cache/book.parquet')
        if not path.exists():
            path=download(base+'emozilla/pg19-test/resolve/c5e39bf32e33f9111323aa68d7d9000d22722035/data/test-00000-of-00001-29a571947c0b5ccc.parquet',BASE/'pg19.parquet')
        assert sha(path)=='9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc'
        col='text'
    elif tag=='ru':
        path=download(base+'kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/validation-00000-of-00001.parquet',Path('cache/sber.parquet'))
        col='context'
    else:raise KeyError(tag)
    raw=pq.read_table(path,columns=[col])[0].to_pylist()
    return raw,sha(path)
def examples(tok,tag,T=2048):
    raw,signature=documents(tag)
    meta=[];out=[]
    def en(s):return tok.encode(s,add_special_tokens=False).ids
    if tag=='pg':
        rng=np.random.default_rng(85025)
        assert len(raw)==100
        for i in rng.permutation(len(raw)):
            y=en(raw[i])
            if len(y)<3*T:continue
            k=int(rng.integers(T,len(y)-2*T+1))
            meta.append({'documents':[int(i)],'offset':k,'size':len(y)})
            out.append(y[k:k+T])
            if len(meta)==32:break
        assert len(meta)==32
    else:
        z=[];seen=set();docs=[]
        for i,s in enumerate(raw):
            text=s.strip()+'\n'
            if not text.strip() or text in seen:continue
            seen.add(text);docs.append(i)
            z+=en(text)
            if len(z)>=T:
                out.append(z[:T]);meta.append({'documents':docs,'offset':0,'size':len(z)})
                z=[];docs=[]
                if len(meta)==16:break
        assert len(meta)==16
    assert len({i for r in meta for i in r['documents']})==sum(len(r['documents']) for r in meta)
    a=np.asarray(out,'int64')
    assert a.shape==(32 if tag=='pg' else 16,T)
    return a,dict(source=signature,tag=tag,digest=digest(a),segments=meta)
def collect(out):
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for k in ('pg','ru'):
        a,d=examples(tok,k)
        print(k,a.shape,d['digest'],d['source'],len(set(i for r in d['segments'] for i in r['documents'])),flush=True)
        (out/(k+'.json')).write_text(json.dumps(d,indent=2))
if __name__=='__main__':collect('reports/native/long-data')
