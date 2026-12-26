"""Materialize deterministic, independently deduplicated context sets; never run a model."""
from common import *
import pyarrow as pa, pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
def documents(split):
    f=pq.ParquetFile(DATA/(split+'.parquet'))
    for b in f.iter_batches(512,columns=['text'],use_threads=False):
        for text in b[0].to_pylist():
            if text and text.strip(): yield text.strip()
def candidate(x):
    names=visible_names(x)
    for p,t in enumerate(names):
        if p<2 or t<20: continue
        start=max(0,t-T)
        loc=[i for i in names[:p] if start<=i<t-1]
        if len(loc)<2 or len(loc)>5 or t-1 in names: continue
        src=[i for i in loc if x[i]==x[t]]
        if len(src)!=1 or t-src[0]<8: continue
        if not (len(loc)==2 or len(set(x[i] for i in loc))>=3): continue
        a=x[start:t+1]
        if any(v in HELD for v in a):continue
        pos=src[0]-start
        positions=[i-start for i in loc]
        assert positions==visible_names(a[:-1])
        yield a,positions,pos,start
def build():
    meta=json.loads((AD/'corpus.json').read_text())
    assert sha(DATA/'train.parquet')==meta['source_train'] and sha(DATA/'val.parquet')==meta['source_val']
    assert hashlib.sha256(TOK.to_str().encode()).hexdigest()==meta['tokenizer']
    seen={mark(doc) for doc in documents('val')}
    seen_prefix=set()
    # Dataset order is independent of model, seed and output. Split every window before model fitting.
    sizes={'train':2560,'dev':384,'test':1024,'many':384,'guard':192,'guard_dev':64}
    rows={k:[] for k in sizes}
    halves={k:[[],[]] for k in ['train','dev','test']}
    def save(part,r):
        rows[part].append(r)
    for docno,story in enumerate(documents('train')):
        sig=mark(story)
        if sig in seen:continue
        seen.add(sig)
        if docno<74000:continue
        x=TOK.encode(story,add_special_tokens=False).ids
        if 1 in x:continue
        guard=next((k for k in ['guard_dev','guard'] if len(rows[k])<sizes[k]),None)
        if guard and len(x)>T:
            if rowhash(x[:T]) in seen_prefix:continue
            seen_prefix.add(rowhash(x[:T]))
            save(guard,(docno,0,x[:T+1],[],-1))
            continue
        for a,p,i,start in candidate(x):
            h=rowhash(a[:-1])
            if h in seen_prefix:continue
            if len(p)==2:
                side=p.index(i)
                part=next((k for k in ['train','dev','test'] if len(halves[k][side])<sizes[k]//2),None)
                if part is None:continue
                halves[part][side].append((docno,start,a,p,i))
            elif len(rows['many'])<sizes['many']:
                save('many',(docno,start,a,p,i))
            else:continue
            seen_prefix.add(h)
            break
        if docno%5000==0:
            print('scanned',docno,{k:[len(l) for l in v] for k,v in halves.items()},len(rows['many']),flush=True)
        if all(all(len(v)==sizes[k]//2 for v in pair) for k,pair in halves.items()) and len(rows['many'])>=sizes['many']:break
    for part,(left,right) in halves.items():
        rows[part]=[r for pair in zip(left,right) for r in pair]
    manifest={'data_sha':meta['source_train'],'bpe_sha':meta['tokenizer'],'excluded_early':74000,'last_doc':docno,'splits':{}}
    with open('cases.tsv','w') as f:
        print('split\tdoc\tstart\ttokens\tsource\tpositions\ttarget\tprefix_sha256',file=f)
        for part,rr in rows.items():
            n=len(rr)
            assert n>0,part
            x=np.zeros((n,T),np.int16)
            d=dict(x=x,alias=x.copy(),mask=np.zeros((n,T),bool))
            d.update({k:np.zeros(n,np.int32) for k in ['doc','start','len','src','dst','label','alt']})
            for j,(doc,start,a,p,i) in enumerate(rr):
                prefix=np.asarray(a[:-1],dtype=np.int16)
                m=len(prefix)
                table={}
                renamed=prefix
                if p and part!='train':
                    renamed,table=renaming(prefix,p,'dev' if part=='dev' else 'test',doc+110000)
                d['x'][j,:m]=prefix
                d['alias'][j,:m]=renamed
                d['mask'][j,p]=True
                others=[q for q in p if q!=i]
                for k,v in [('doc',doc),('start',start),('len',m),('src',i),('dst',others[-1] if others else -1),('label',a[-1]),('alt',table.get(a[-1],a[-1]))]:d[k][j]=v
                print(part,doc,start,m,i,','.join(map(str,p)),a[-1],rowhash(prefix),sep='\t',file=f)
            np.savez_compressed(CACHE/(part+'.npz'),**d)
            manifest['splits'][part]=dict(n=n,minlen=int(d['len'].min()),avglen=float(d['len'].mean()),mean_gap=float(np.mean(d['len']-d['src'])),sha=sha(CACHE/(part+'.npz')))
    manifest['cases_sha']=sha('cases.tsv')
    write_json('corpus.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=='__main__':build()
