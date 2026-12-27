"""DK. Exact greedy prompt lookup on previously published editing tasks.
No reference solution or tests are read. Input snippets remain inert text.
"""
import json,gzip,sys,time,random
from pathlib import Path
import numpy as np
from intsafe.decoder import get,cpu_meta,sha,state_hash,session,blank,forward,rt
from intsafe.prefix import rewrite_window
from intsafe.ragged import ragged
from intsafe.decoder_staged import trim,write
from guard.edit_inputs import receive,SOURCES
def cases(tok,n):
    import pyarrow.parquet as pq
    t=pq.read_table(receive('orig'),columns=['before','instruction_descriptive'],use_threads=False).to_pylist()
    result=[]
    for i in sorted(range(len(t)),key=lambda i:sha(f'DK26/{i}'.encode())):
        src=t[i]['before'];edit=t[i]['instruction_descriptive']
        user='Edit the Python code as requested. Return the revised code only.\n'+edit+'\n'+'```python\n'+src+'\n```'
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n```python\n'
        ids=tok.encode(prompt,add_special_tokens=False).ids
        text=tok.encode(src,add_special_tokens=False).ids
        if len(ids)>320 or len(text)<32:continue
        result.append((i,sha(prompt.encode()),ids,text))
        if len(result)==n:break
    assert len(result)==n
    return result
def offer(source,seen):
    if len(seen)<3:
        if seen==source[:len(seen)]:return source[len(seen):len(seen)+7]
        return []
    for k in range(min(len(seen),12),2,-1):
        s=seen[-k:]
        for j in range(len(source)-k-7+1):
            if source[j:j+k]==s:return source[j+k:j+k+7]
    return []
def decode(main,block,src,C,a,tok,eos,L=32):
    history=[];preds=[];calls=[];rt_seconds=0.
    m0=next(iter(C.values())).shape[2]
    start=time.perf_counter()
    while len(history)<L:
        draft=offer(src,[a]+history) if block is not None and len(history)+8<=L else []
        ids=[history[-1] if history else a]+draft
        v,cache,sec=forward(block if draft else main,C,ids,True)
        rt_seconds+=sec
        w=v.argmax(1).tolist()
        s=next((k+1 for k,b in enumerate(draft) if w[k]!=b),len(ids))
        calls.append((len(ids),s,sec))
        history.extend(w[:s])
        preds.append(v[:s])
        C=cache if s==len(ids) else {k:y[:,:,:m0+len(history)].copy() for k,y in cache.items()}
    elapsed=time.perf_counter()-start
    assert len(history)==L and all(y.shape[2]==m0+L for y in C.values())
    offsets=[a]+history
    stop=next((k for k,i in enumerate(offsets) if i in eos),len(offsets))
    view=tok.decode(offsets[:stop],skip_special_tokens=True)
    return dict(words=history,stop=stop,visible=sha(view.encode()),natural=sha(np.asarray(offsets[:stop],'<i4').tobytes()),
                seconds=elapsed,runtime=rt_seconds,schedule=calls,
                logits=[sha(x.tobytes()) for v in preds for x in v],
                kv=[state_hash({k:y[:,:,j:j+1] for k,y in C.items()}) for j in range(m0,m0+L)])
def run(dest='data/dklocal/dk-smol.json.gz',root='cache/cq',n=36):
    from tokenizers import Tokenizer
    n=int(n);dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    tag='smol'
    if root=='AUTO':root=None
    item=json.loads(Path(__file__).with_name('decoder_files.json').read_text())[tag]
    files=item['files']
    tok=Tokenizer.from_str(get(files['tokenizer.json'],tag,root).decode())
    cfg=json.loads(get(files['config.json'],tag,root))
    rows=cases(tok,n)
    eos=cfg['eos_token_id']
    if not isinstance(eos,list):eos=[eos]
    print('DK inputs',len(rows),clock(),flush=True)
    blob=get(files['onnx/model_int8.onnx'],tag,root)
    main=session(blob,True,1);E=blank(main,cfg)
    code,meta=rewrite_window(blob,8)
    del blob;trim()
    graph,detail=ragged(code,8,True,True)
    del code;trim()
    fixed=session(graph,True,1);gh=sha(graph)
    del graph;trim()
    print('DK graph',gh,clock(),flush=True)
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=item,aligned=gh,transform=meta,attention=detail,source=SOURCES['orig'][-1],
              n=n,tag=tag,setup=clock(),eos=eos,limit=32,runs=[])
    if dest.exists():
        old=json.load(gzip.open(dest))
        for k in ('cpu','version','model','aligned','limit','source','n'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock();write(dest,data)
    nets=dict(base=main,aligned=fixed,serial=None)
    for j,(doc,h,ids,src) in enumerate(rows):
        if j<len(data['runs']):
            assert data['runs'][j]['prompt']==h
            continue
        t1=time.perf_counter();v,C,t=forward(main,E,ids,True);a=int(v[-1].argmax());pre=time.perf_counter()-t1
        modes=list(nets);random.Random(int(h[:14],16)).shuffle(modes)
        row=dict(document=doc,prompt=h,length=len(ids),source_len=len(src),prefill=pre,ort=t,
                 first=a,digest=state_hash(C),plan=modes,arms={})
        for k in modes:
            row['arms'][k]=decode(main,nets[k],src,C,a,tok,eos)
            assert state_hash(C)==row['digest']
        data['runs'].append(row)
        if (j+1)%4==0 or j+1==n:
            checkpoint()
            z=data['runs']
            print('DK',j+1,'changed',*[sum(r['arms'][k]['words']!=r['arms']['serial']['words'] for r in z) for k in ('base','aligned')],
                  'time(s) base, aligned, serial',*[round(sum(r['arms'][k]['seconds'] for r in z),3) for k in nets],clock(),flush=True)
    data['complete']=True;checkpoint();print('DK done',clock())
if __name__=='__main__':run(*sys.argv[1:])
