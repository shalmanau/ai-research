"""DJ. Actual two-model greedy speculative decoding of unseen questions.
Retain a cache after every decision; remove only proposals the verifier rejected.
"""
import json,gzip,sys,time,random
import numpy as np
from pathlib import Path
from intsafe.decoder import get,cpu_meta,sha,state_hash,session,blank,forward,rt
from intsafe.prefix import rewrite_window
from intsafe.ragged import ragged
from intsafe.after_reject import cropped
from intsafe.decoder_staged import trim,write
from intsafe.probability import cases,SETS
def slot(cache,j):
    return state_hash({k:v[:,:,j:j+1] if j>=0 else v[:,:,j:][:,:,:1] for k,v in cache.items()})
def live(tok,eos,C,D,a,target,small,limit=16):
    # C and D hold exactly the prefix preceding a. The two-token verification call
    # either consumes just a, or consumes both a and b. In the latter case the
    # draft must process b once before the next iteration.
    steps=[];words=[];draft=[];main=0.;aux=0.
    while len(words)<limit:
        first=len(words)
        if small is None:
            v,C,t=forward(target,C,[a],True);main+=t
            item=dict(start=a,b=None,keep=False,guess=None,at=first)
            out=v;loc=[-1]
        else:
            d,D,u=forward(small,D,[a],True);aux+=u
            b=int(d[0].argmax());draft.append(u)
            v,next_cache,t=forward(target,C,[a,b],True);main+=t
            r=int(v[0].argmax());ok=b==r
            keep=ok and first+1<limit
            item=dict(start=a,b=b,keep=keep,guess=sha(d[0].tobytes()),at=first)
            if keep:
                C=next_cache
                out=v;loc=[-2,-1]
                if first+2<limit:
                    _,D,u=forward(small,D,[b],True);aux+=u;draft.append(u)
            else:
                C=cropped(next_cache,C)
                out=v[:1];loc=[-1]
        item.update(seconds=t,ids=[],logits=[],kv=[])
        for values,pos in zip(out,loc):
            a=int(values.argmax());words.append(a)
            item['ids'].append(a)
            item['logits'].append(sha(values.tobytes()))
            item['kv'].append(slot(C,pos))
        steps.append(item)
    assert len(words)==limit
    upto=next((k+1 for k,t in enumerate(words) if t in eos),limit)
    text=tok.decode(words[:upto],skip_special_tokens=True)
    return dict(steps=steps,ids=words,natural=upto,text=sha(text.encode()),bytes=len(text.encode()),
                time=main+aux,main=main,small=aux,draft=draft)
def go(dest,start=24,count=24,root='AUTO',data='AUTO'):
    from tokenizers import Tokenizer
    start,count=int(start),int(count)
    if root=='AUTO':root=None
    if data=='AUTO':data=None
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print('DJ',start,*a,clock(),flush=True)
    cat=json.loads(Path(__file__).with_name('decoder_files.json').read_text())
    dr,ref=cat['smol'],cat['medium']
    assert dr['files']['tokenizer.json'][1:]==ref['files']['tokenizer.json'][1:]
    tok=Tokenizer.from_str(get(dr['files']['tokenizer.json'],'smol',root).decode())
    docs=[r for r in cases(tok,data,start+count) if r['order']>=start]
    assert len(docs)==4*count
    log('docs',len(docs))
    def model(tag):
        f=cat[tag]['files']
        return get(f['onnx/model_int8.onnx'],tag,root),json.loads(get(f['config.json'],tag,root))
    sb,sc=model('smol')
    small=session(sb,True,1);de=blank(small,sc)
    del sb;trim()
    blob,cfg=model('medium')
    code,meta=rewrite_window(blob,2)
    graph,alignment=ragged(code,2,True,True)
    del code;trim()
    main=session(blob,True,1);ce=blank(main,cfg)
    del blob;trim()
    fixed=session(graph,True,1);gh=sha(graph)
    del graph;trim()
    log('aligned',gh)
    eos=cfg['eos_token_id']
    if not isinstance(eos,list):eos=[eos]
    out=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=ref,proposal=dr,aligned=gh,transform=meta,attention=alignment,
              start=start,count=len(docs),tag='medium',setup=clock(),eos=eos,limit=16,
              sources={k:v[-1] for k,v in SETS.items()},runs=[])
    if dest.exists():
        old=json.load(gzip.open(dest))
        for k in ('cpu','version','model','proposal','aligned','start','count','limit'):assert old[k]==out[k]
        out['runs']=old['runs']
    def checkpoint():
        out['seconds']=clock();write(dest,out)
    modes={'base':(main,small),'aligned':(fixed,small),'serial':(main,None)}
    for j,item in enumerate(docs):
        if j<len(out['runs']):
            assert out['runs'][j]['prompt_sha']==item['prompt_sha']
            continue
        ids=item['ids']
        z,C,tpre=forward(main,ce,ids,True);a=int(z[-1].argmax())
        _,D,tdraft=forward(small,de,ids,True)
        d={k:v for k,v in item.items() if k!='ids'}
        order=list(modes);random.Random(int(item['prompt_sha'][:14],16)).shuffle(order)
        d.update(length=len(ids),first=a,prefill=tpre,extra=tdraft,digest=state_hash(C),draft_cache=state_hash(D),plan=order,arms={})
        for arm in order:
            d['arms'][arm]=live(tok,eos,C,D,a,*modes[arm])
            assert state_hash(C)==d['digest'] and state_hash(D)==d['draft_cache']
        out['runs'].append(d)
        if j<2 or (j+1)%4==0:
            log(j+1,'different',[(arm,sum(q['arms'][arm]['ids']!=q['arms']['serial']['ids'] for q in out['runs'])) for arm in ('base','aligned')])
            checkpoint()
    out['complete']=True;checkpoint();log('done')
if __name__=='__main__':go(*sys.argv[1:])
