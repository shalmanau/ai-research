"""DD. Measure answer changes caused by two fixed rejected words on ARC-Easy.
No sampling, no lookahead before choosing the two candidate words.
"""
from intsafe.decoder import (inputs,get,cpu_meta,sha,state_hash,session,blank,record,score,forward,
                             rewrite_window,np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.ragged import ragged
from intsafe.decoder_staged import trim,write
from intsafe.after_reject import cropped,restore,compare_caches
LETTERS='ABCD'
ARC='https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/train-00000-of-00001.parquet'
DIGEST='b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5'
def atom(tok,word):
    actual=tok.encode(' '+word,add_special_tokens=False).ids
    if len(actual)!=1:raise ValueError((word,actual))
    return actual[0]
def source(tok,n,arc=None):
    import pyarrow as pa,pyarrow.parquet as pq
    import urllib.request
    b=Path(arc).read_bytes() if arc else urllib.request.urlopen(ARC,timeout=60).read()
    assert sha(b)==DIGEST
    rows=pq.ParquetFile(pa.BufferReader(b)).read(use_threads=False).to_pylist();records=[]
    for i in sorted(range(len(rows)),key=lambda i:sha(('DD26/'+str(i)).encode())):
        r=rows[i];ch=r['choices']
        if list(ch['label'])!=list(LETTERS) or len(ch['text'])!=4 or r['answerKey'] not in LETTERS:continue
        body=r['question']+'\n'+'\n'.join(x+'. '+q for x,q in zip(ch['label'],ch['text']))
        body+='\nChoose the best answer. Reply with the letter A, B, C, or D.'
        prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\nThe answer'
        ids=tok.encode(prompt,add_special_tokens=False).ids
        assert ids[-1]==atom(tok,'answer')
        if len(ids)>224:continue
        records.append((i,ids,sha(prompt.encode()),r['answerKey']))
        if len(records)==n:break
    assert len(records)==n
    return records
def choose(z,ids):
    u=z[ids]
    return dict(raw=record(z),letter=LETTERS[int(u.argmax())],logits=u.tolist(),gap=record(u)['gap'])
def trial(net,proposal,C,a,b,r,letters,clean):
    f,Q,t=forward(proposal,C,[a,b],True)
    kee=cropped(Q,C);code=state_hash(kee);p=record(f[0])
    diff=compare_caches(kee,clean)
    branch=dict(guess=b,pred=p,kv=code,cells=diff['changed'],seconds=t)
    if p['token']!=r:return branch
    z,_,dt=forward(net,kee,[r],True)
    branch.update(post=choose(z[0],letters),next_seconds=dt)
    return branch
def run(dest,tag='smol',n=384,root='AUTO',arc='AUTO',threads=1):
    n=int(n);threads=int(threads)
    if root=='AUTO':root=None
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,*a,clock(),flush=True)
    import json
    from tokenizers import Tokenizer
    item=json.loads(Path(__file__).with_name('decoder_files.json').read_text())[tag]
    files=item['files']
    tok=Tokenizer.from_str(get(files['tokenizer.json'],tag,root).decode())
    cfg=json.loads(get(files['config.json'],tag,root))
    rows=source(tok,n,arc if arc!='AUTO' else None)
    a,r,b,c=[atom(tok,w) for w in ('answer','is','was','could')]
    assert len({a,r,b,c})==4
    letters=[atom(tok,x) for x in LETTERS]
    blob=get(files['onnx/model_int8.onnx'],tag,root);net=session(blob,True,threads)
    empty=blank(net,cfg)
    code,meta=rewrite_window(blob,2);del blob;trim()
    graph,detail=ragged(code,2,True,True)
    del code;trim()
    log('built',meta['matmuls'],detail)
    h=sha(graph);aligned=session(graph,True,threads);del graph;trim()
    models={'base':net,'aligned':aligned}
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=0,count=n,flag=True,runs=[],complete=False,threads=threads,digest=DIGEST,
        tokens=[a,r,b,c],letters=letters,setup=dict(**meta,**detail,g_hash=h,init=clock()))
    log('ready')
    prev=0
    if dest.exists():
        p=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('tag','cpu','model','version','threads','start','count','tokens','letters'):assert p[k]==d[k]
        assert p['setup']['g_hash']==h
        d['runs']=p['runs'];prev=p['seconds']
    def save():d['seconds']=clock()+prev;write(dest,d)
    for num,(i,ids,digest,gold) in enumerate(rows):
        if num<len(d['runs']):continue
        z,C,tpre=forward(net,empty,ids[:-1],True)
        y,K,ts=forward(net,C,[a],True)
        clean=state_hash(K);old=state_hash(C)
        ref,_,tref=forward(net,K,[r],True)
        rec=dict(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),prompt=digest,
              length=len(ids),pre=old,kv=clean,times=[tpre,ts,tref],serial=record(y[0]),answer=choose(ref[0],letters),arms={})
        order=list(models);random.Random(1863+i).shuffle(order)
        for key in order:
            proposal=models[key]
            def branch(word):return trial(net,proposal,C,a,word,r,letters,K)
            trials=[branch(b),branch(c)]
            common=all(t['pred']['token']==r for t in trials) and rec['serial']['token']==r
            same=trials[0]['kv']==trials[1]['kv']
            u=dict(trials=trials,eligible=common,same_kv=same)
            if common:
                left,right=[t['post'] for t in trials]
                raw=left['raw']['token']!=right['raw']['token']
                diff=left['letter']!=right['letter']
                u.update(diff=diff,raw=raw)
                if diff or raw:
                    # Fresh calls for both words in reverse order. Then surgically
                    # replace the surviving entry only and score from the new cache.
                    checks=[]
                    for t in trials[::-1]:
                        q=t['guess']
                        f,Q,_=forward(proposal,C,[a,q],True)
                        keep=cropped(Q,C)
                        assert state_hash(keep)==t['kv'] and record(f[0])==t['pred']
                        again,_,_=forward(net,keep,[r],True)
                        assert choose(again[0],letters)==t['post']
                        repaired,_,_=forward(net,restore(keep,K),[r],True)
                        assert choose(repaired[0],letters)==rec['answer']
                        checks.append([sha(again[0].tobytes()),sha(repaired[0].tobytes())])
                    u['checks']=checks
            rec['arms'][key]=u
        assert state_hash(C)==old and state_hash(K)==clean
        rec['gold']=gold
        d['runs'].append(rec)
        if num<3 or not (num+1)%16:
            log('row',num+1,'eligible/diff/raw/cache',[(key,sum(t['arms'][key]['eligible'] for t in d['runs']),
                sum(t['arms'][key].get('diff',0) for t in d['runs']),sum(t['arms'][key].get('raw',0) for t in d['runs']),
                sum(not t['arms'][key]['same_kv'] for t in d['runs'])) for key in models])
            save()
    d['complete']=True;save();log('done')
if __name__=='__main__':run(*sys.argv[1:])
