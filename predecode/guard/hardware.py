"""Real greedy generation via the installed transformers implementation. CPU, batch one."""
from pathlib import Path
import contextlib,os,sys,hashlib,time,csv,json,random
import numpy as np
from guard.cliff import table
from guard.hf_guard import protect_lookup
from thought.assets import receive
import torch as t
from tokenizers import Tokenizer
MODELS={
 's':('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2','80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'),
 'm':('HuggingFaceTB/SmolLM2-360M-Instruct','a10cc1512eabd3dde888204e902eca88bddb4951','e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e'),
 'q':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775','fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'),
 'c':('Qwen/Qwen2.5-Coder-0.5B-Instruct','ea3f2471cf1b1f0db85067f1ef93848e38e88c25','f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44'),
 't':('Qwen/Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca','f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b')}
def load(tag,threads=1,device='cpu',dtype='float32'):
    t.set_num_threads(threads)
    from transformers import AutoModelForCausalLM,__version__
    name,rev,check=MODELS[tag]
    base=Path(os.environ.get('CB_CACHE','cache'))/name.split('/')[-1]
    if tag=='t' and not base.exists() and Path('/dev/shm/by/q3-small').exists():base=Path('/dev/shm/by/q3-small')
    pref='https://huggingface.co/'+name+'/resolve/'+rev+'/'
    for key in ('config.json','model.safetensors','tokenizer.json'):
        receive(pref+key,base/key,check if key=='model.safetensors' else None)
    model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,use_safetensors=True,
                dtype=getattr(t,dtype),attn_implementation='sdpa',trust_remote_code=False).eval().to(device)
    model.generation_config.do_sample=False
    for a in ('top_p','temperature','top_k'):setattr(model.generation_config,a,None)
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    print('loaded',name,__version__,str(t.__version__),threads,dtype,flush=True)
    return model,tok
def hashseq(y):
    return hashlib.sha256(np.asarray(y,dtype='<i4').tobytes()).hexdigest()
def equal_prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
@t.inference_mode()
def generate(model,p,limit,w,arm,*,ngram=2):
    device=model.device
    x=t.tensor([p],dtype=t.long,device=device)
    kwargs=dict(input_ids=x,attention_mask=t.ones_like(x),use_cache=True,do_sample=False,
                pad_token_id=model.config.eos_token_id,max_new_tokens=limit)
    if arm!='serial':
        kwargs.update(prompt_lookup_num_tokens=w if arm=='base' else w+1,
                      max_matching_ngram_size=ngram)
    shapes=[]
    def tally(m,args,kwargs):shapes.append(kwargs['input_ids'].shape[1])
    hook=model.register_forward_pre_hook(tally,with_kwargs=True)
    def sync():
        if device.type=='cuda':t.cuda.synchronize()
    try:
        sync();t0=time.perf_counter()
        ctx=protect_lookup(model,w) if arm=='guard' else contextlib.nullcontext()
        with ctx as audit:
            out=model.generate(**kwargs)
        sync();sec=time.perf_counter()-t0
    finally:hook.remove()
    ids=out[0,len(p):].tolist()
    r=dict(arm=arm,prompt=len(p),limit=limit,tokens=len(ids),sha=hashseq(ids),calls=len(shapes),
           positions=sum(shapes)-len(p)+1,seconds=sec,repairs=0,virtual=-1,excess=None)
    if audit:
        assert len(audit)==1
        g=audit[0].control
        assert g.y==ids and g.closed and g.verified==len(shapes)
        assert sum(shapes)-len(p)+1==g.verified+audit[0].drafts
        t1=np.arange(1,len(ids)+1)
        excess=np.searchsorted([s.end for s in g.steps],t1)-np.searchsorted(g.ref_ends,t1)
        r.update(repairs=audit[0].repairs,virtual=g.completed,excess=int(excess.max()))
        assert r['excess']<=0
    return r,ids
def test(model,tok,w,rows,anchors,digits,case,arms,trial=0,verbose=True):
    prompt,answer=table(w,rows,anchors,digits,case)
    p=tok.encode(prompt,add_special_tokens=False).ids
    y=tok.encode(answer,add_special_tokens=False).ids
    assert len(p)==len(prompt) and len(y)==len(answer)
    assert tok.encode(prompt+answer,add_special_tokens=False).ids==p+y
    info=dict(width=w,rows=rows,anchors=anchors,digits=digits,condition=case,trial=trial,expected=hashseq(y))
    metrics=[];results={}
    for i,arm in enumerate(arms):
        r,b=generate(model,p,len(y),w,arm,ngram=8 if arm=='long' else 2)
        r.update(info,order=i,matching=equal_prefix(y,b),exact=int(b==y))
        if verbose:print(case,w,arm,r['calls'],'pos',r['positions'],'s',round(r['seconds'],3),'match',r['matching'],len(y),'sha',r['sha'][:10],flush=True)
        metrics.append(r);results[arm]=b
        if b==y and case=='shift' and arm!='long':
            k={'base':rows,'wide':1+w*(rows-1),'serial':len(y),'guard':rows}[arm]
            assert r['calls']==k,(arm,r,k)
    ref=results.get('base',results[arms[0]])
    for r in metrics:
        r.update(shared=equal_prefix(results[r['arm']],ref),same=int(results[r['arm']]==ref))
    return metrics
def dump(file,rows):
    tmp=Path(file).with_suffix('.part')
    with tmp.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    tmp.replace(file)
def pilot(tag):
    model,tok=load(tag)
    rows=test(model,tok,10,12,16,'012','shift',['base','guard','wide','serial'])
    dump(f'results/cb-first-{tag}.csv',rows)
if __name__=='__main__':pilot(sys.argv[1])
