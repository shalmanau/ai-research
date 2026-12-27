"""DF. Score the exact samples again at unchanged parameters, in blocks of eight."""
from intsafe.decoder import (get,cpu_meta,sha,state_hash,session,blank,record,score,forward,
                             rewrite_window,np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.ragged import ragged
from intsafe.decoder_staged import trim,write
from intsafe.dc_exact import delta,mismatch
import urllib.request
SETS={
 'mbpp':('google-research-datasets/mbpp','4bb6404fdc6cacfda99d4ac4205087b89d32030c','sanitized/test','e9e9efa2c0d59ef5e55537a9d126b8f875d5ac010a8d75628d76824884e15850'),
 'human':('openai/openai_humaneval','7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544','openai_humaneval/test','2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6'),
 'gsm':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main/train','ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Easy/train','b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5')}
def cases(tok,root,n):
    import pyarrow as pa,pyarrow.parquet as pq
    items=[]
    for task,(name,rev,f,h) in SETS.items():
        url='https://huggingface.co/datasets/'+name+'/resolve/'+rev+'/'+f+'-00000-of-00001.parquet'
        b=(Path(root)/('by-'+task+'.parquet')).read_bytes() if root else urllib.request.urlopen(url,timeout=160).read()
        assert sha(b)==h
        rows=pq.ParquetFile(pa.BufferReader(b)).read(use_threads=False).to_pylist();used=0
        for i in sorted(range(len(rows)),key=lambda i:sha(f'DF26/{task}/{i}'.encode())):
            r=rows[i]
            if task=='arc':
                ch=r['choices'];body=r['question']+'\n'+'\n'.join(x+'. '+q for x,q in zip(ch['label'],ch['text']))
                body+='\nExplain your reasoning, then give the correct letter.'
            elif task=='mbpp':
                body='Write a Python function for this problem. Output code only.\n'+r['prompt']
            elif task=='human':
                body='Complete this function. Reply with the Python function only.\n'+r['prompt']
            elif task=='gsm':
                body=r['question']+'\nSolve the problem step by step and give the final numerical answer.'
            prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n'
            ids=tok.encode(prompt,add_special_tokens=False).ids
            if len(ids)<16 or len(ids)>320:continue
            items.append(dict(domain=task,index=i,order=used,prompt_sha=sha(prompt.encode()),ids=ids))
            used+=1
            if used>=n:break
        assert used==n
    return sorted(items,key=lambda q:(q['order'],q['domain']))
def logp(u):
    v=u.astype('f8');v-=v.max()
    return v-np.log(np.exp(v).sum())
def draw(u,g):
    v=logp(u)
    c=np.exp(v).cumsum()
    return min(len(v)-1,int(np.searchsorted(c,g.random(),side='right')))
def step(q,y):
    return dict(**record(q),observed=y,logprob=float(logp(q)[y]))
def front(q,ref,y):
    w=score(q,ref);v=logp(q);u=logp(ref)
    return dict(**w,observed=y,logprob=float(v[y]),changed=mismatch(q,ref),
                kl=float(np.dot(np.exp(u),u-v)))
def main(dest,tag='smol',n=24,root='AUTO',data='AUTO',threads=1):
    n,threads=int(n),int(threads)
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    if root=='AUTO':root=None
    if data=='AUTO':data=None
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,*a,clock(),flush=True)
    from tokenizers import Tokenizer
    item=json.loads(Path(__file__).with_name('decoder_files.json').read_text())[tag]
    files=item['files']
    tok=Tokenizer.from_str(get(files['tokenizer.json'],tag,root).decode())
    cfg=json.loads(get(files['config.json'],tag,root))
    items=cases(tok,data,n)
    eps=cfg.get('eos_token_id',[])
    if not isinstance(eps,list):eps=[eps]
    blob=get(files['onnx/model_int8.onnx'],tag,root)
    log('model')
    main=session(blob,True,threads)
    empty=blank(main,cfg)
    models=dict(base=main)
    code,meta=rewrite_window(blob,8)
    del blob;trim()
    graph,detail=ragged(code,8,True,True)
    trim()
    log('built',meta['matmuls'],detail)
    h=sha(graph)
    models['aligned']=session(graph,True,threads)
    del graph;trim()
    log('aligned ready')
    models['local']=session(code,True,threads)
    del code;trim()
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=0,count=len(items),flag=True,runs=[],complete=False,threads=threads,eos=eps,
        data={k:v[-1] for k,v in SETS.items()},numpy=np.__version__,
        setup=dict(**meta,**detail,g_hash=h,init=clock()))
    log('ready')
    prev=0
    if dest.exists():
        r=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('tag','cpu','model','version','threads','start','count','data','numpy'):assert r[k]==d[k]
        assert r['setup']['g_hash']==h
        d['runs']=r['runs'];prev=r['seconds']
    def save():d['seconds']=clock()+prev;write(dest,d)
    for num,it in enumerate(items):
        if num<len(d['runs']):continue
        ids=it['ids']
        z,C,tpre=forward(main,empty,ids,True)
        seed=int(sha(('DF26/sample/'+it['prompt_sha']).encode())[:16],16)
        gen=np.random.Generator(np.random.PCG64(seed))
        a=draw(z[-1],gen)
        rec={k:v for k,v in it.items() if k!='ids'}
        rec.update(prefill=tpre,length=len(ids),seed=seed,first=a,digest=state_hash(C),blocks=[])
        states={key:C for key in models}
        for j in range(4):
            seq=[a];u=[];times=[]
            for _ in range(8):
                out,C,t=forward(main,C,seq[-1:],True)
                times.append(t);u.append(out[0]);seq.append(draw(u[-1],gen))
            a=seq[-1]
            order=list(models);random.Random(seed+j).shuffle(order)
            block=dict(start=seq[0],serial=[step(z,y) for z,y in zip(u,seq[1:])],
                       times=times,order=order,expected=state_hash(C),arms={})
            for k in order:
                old=states[k];before=state_hash(old)
                z,V,spent=forward(models[k],old,seq[:8],True)
                assert delta(old,V,len(ids)+8*j)[0]==0 and before==state_hash(old)
                states[k]=V
                diff,total=delta(V,C)
                block['arms'][k]=dict(seconds=spent,from_cache=before,kv=state_hash(V),
                                     kv_count=total,kv_changed=diff,vocab=len(z[0]),
                                     cells=[front(w,q,y) for w,q,y in zip(z,u,seq[1:])])
            rec['blocks'].append(block)
        d['runs'].append(rec)
        if num<3 or not (num+1)%4:
            stats={}
            for key in order:
                def seqs():return ((b,b['arms'][key]) for r in d['runs'] for b in r['blocks'])
                stats[key]=[sum(abs(np.exp(v['logprob']-s['logprob'])-1)>.2 for b,a in seqs() for v,s in zip(a['cells'],b['serial'])),
                    sum(q['changed'] for b,a in seqs() for q in a['cells']),sum(a['kv']!=b['expected'] for b,a in seqs())]
            log('row',num+1,'outside/drift/caches',stats);save()
    d['complete']=True;save();log('done')
if __name__=='__main__':main(*sys.argv[1:])
