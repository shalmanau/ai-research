"""Autoregressive target and causal draft on the exact same prefixes. No answers or weights are exported."""
from pathlib import Path
import math,sys,os,json,gzip,time,hashlib,platform,collections
import numpy as np
import torch as t
from guard.hardware import MODELS,receive,load,hashseq
from guard.race import compare
import pyarrow.parquet as pq
MODELS.update({
 'u':('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306','dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'),
 'l':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674','f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8')})
SETS={
 'mbpp':('google-research-datasets/mbpp','4bb6404fdc6cacfda99d4ac4205087b89d32030c','sanitized/test'),
 'human':('openai/openai_humaneval','7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544','openai_humaneval/test'),
 'gsm':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main/train'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Easy/train')}
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
def get_cases(tok,alt,n,skip=0):
    root=Path(os.environ.get('CK_DATA','/dev/shm/by' if Path('/dev/shm/by/by-mbpp.parquet').exists() else 'cache'))
    keys={};items=[]
    for task,(name,rev,f) in SETS.items():
        p=receive('https://huggingface.co/datasets/'+name+'/resolve/'+rev+'/'+f+'-00000-of-00001.parquet',root/('by-'+task+'.parquet'))
        rows=pq.read_table(p,use_threads=False).to_pylist();used=0
        keys[task]=sha(p.read_bytes())
        for i in sorted(range(len(rows)),key=lambda i:sha(f'CK1/{task}/{i}')):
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
            assert ids==alt.encode(prompt,add_special_tokens=False).ids
            if len(ids)<16 or len(ids)>320:continue
            if used>=skip:items.append(dict(domain=task,index=i,order=used,prompt_sha=sha(prompt),ids=ids))
            used+=1
            if used==skip+n:break
        assert used==skip+n,(task,used)
    return sorted(items,key=lambda q:(q['order'],q['domain'])),keys
def save(dst,data):
    f=Path(dst);f.parent.mkdir(exist_ok=True,parents=True)
    temp=f.with_suffix('.tmp')
    s=json.dumps(data,ensure_ascii=True,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    temp.write_bytes(gzip.compress(s,compresslevel=5,mtime=0));temp.replace(f)
def read(dst):return json.loads(gzip.decompress(Path(dst).read_bytes()))
def label(tag,case):return f"{tag}/{case['domain']}/{case['index']}"
def forward(m,ids,mask,pos,cache):
    out=m.model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
    logits=m.lm_head(out.last_hidden_state[:,-1]).float()
    return logits.cpu().numpy(),out.past_key_values
def pack(seq,eos):
    keys=sorted(seq[0])
    out={key:[r[key] for r in seq] for key in keys}
    return dict(n=len(seq),eos=eos,**out)
@t.inference_mode()
def batch(tag,cases,big,little,limit,temp,checks=False):
    prompts=[z['ids'] for z in cases]
    device=big.device
    end=big.config.eos_token_id
    eos=set(end if isinstance(end,list) else [end])
    pad=min(eos)
    size=len(cases);w=max(map(len,prompts))
    ids=t.tensor([[pad]*(w-len(p))+p for p in prompts],device=device)
    mask=t.tensor([[0]*(w-len(p))+[1]*len(p) for p in prompts],device=device)
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    state1=None;state2=None
    samples=[[] for _ in cases];matches=[[] for _ in cases]
    labels=[label(tag,c) for c in cases]
    done=[False]*size
    audit=[]
    for k in range(limit):
        v,state1=forward(big,ids,mask,pos,state1)
        w,state2=forward(little,ids,mask,pos,state2)
        assert v.shape==w.shape
        y=[pad]*size
        for i in range(size):
            if done[i]:continue
            token,x=compare(labels[i],k,v[i],w[i],temp)
            if checks and i in {0,size-1} and k in {0,3,7,23}:
                full=t.tensor([prompts[i]+samples[i]],device=device)
                ms=t.ones_like(full);ps=ms.cumsum(-1)-1
                rv,_=forward(big,full,ms,ps,None);rw,_=forward(little,full,ms,ps,None)
                alt,b=compare(labels[i],k,rv[0],rw[0],temp)
                audit.append(dict(i=i,k=k,pmaxerr=float(abs(rv[0]-v[i]).max()),qmaxerr=float(abs(rw[0]-w[i]).max()),
                        exact_token=alt==token,exact_rank=b['r']==x['r'],tv_error=abs(b['tv']-x['tv'])))
            y[i]=token;samples[i].append(token);matches[i].append(x)
            done[i]=token in eos
        if all(done):break
        ids=t.tensor(y,device=device).view(-1,1)
        pos=pos[:,-1:]+1;mask=t.cat((mask,t.ones_like(ids)),1)
    result=[]
    for c,m,s,d in zip(cases,matches,samples,done):
        info={k:v for k,v in c.items() if k!='ids'}
        result.append(dict(**info,plen=len(c['ids']),output_sha=hashseq(s),**pack(m,d)))
    return result,audit
def live(dst,tag='ms',n=32,group=4,limit=96,skip=0,device='cpu',seconds=13200,threads=1,temp=.8):
    st=time.monotonic()
    def elapsed():return round(time.monotonic()-st,3)
    import transformers
    t.set_num_threads(threads)
    t.backends.cuda.matmul.allow_tf32=False
    big,tok=load(tag[0],threads,device)
    small,alt=load(tag[1],threads,device)
    assert big.config.vocab_size==small.config.vocab_size
    v=tok.get_vocab();a=alt.get_vocab()
    assert all(v.get(k,i)==i and a.get(k,i)==i for k,i in list(v.items())+list(a.items()))
    cases,keys=get_cases(tok,alt,n,skip)
    opts=dict(pair=tag,n=n,group=group,limit=limit,skip=skip,device=device,temperature=temp,
           threads=threads,weights={s:MODELS[s] for s in tag},cases=keys,rows=4*n,
           torch=str(t.__version__),transformers=str(transformers.__version__),numpy=str(np.__version__),
           dim=big.config.vocab_size,platform=platform.machine(),format=1,timeout=seconds,
           vocab_sizes=[len(v),len(a)],eos=big.config.eos_token_id,
           vocab_sha=[sha(json.dumps(z,sort_keys=True)) for z in (v,a)])
    del v,a
    info=dict(meta=opts,records=[],audit=[],times=[],complete=False)
    if Path(dst).is_file():
        prior=read(dst)
        if json.dumps(opts,sort_keys=True)!=json.dumps(prior['meta'],sort_keys=True):raise ValueError('resume configuration differs')
        info=prior
    print('loaded pair',tag,opts['dim'],'n',len(cases),elapsed(),flush=True)
    for start in range(len(info['records']),len(cases),group*4):
        if time.monotonic()-st>seconds:break
        selected=cases[start:start+group*4]
        before=time.monotonic()
        r,checks=batch(tag,selected,big,small,limit,temp,checks=start==0)
        info['records'].extend(r)
        info['audit'].extend(checks)
        info['times'].append(round(time.monotonic()-before,4));info['complete']=len(info['records'])==len(cases)
        save(dst,info)
        print('batch',start,len(r),'tokens',sum(x['n'] for x in r),'checks',len(checks),'sec',info['times'][-1],elapsed(),flush=True)
    return info
if __name__=='__main__':
    args=[f(x) for f,x in zip((str,str,int,int,int,int,str,int,int,float),sys.argv[1:])]
    live(*args)
