import os,math,random,json,time,tempfile,hashlib,threading,concurrent.futures as cf,sys
from pathlib import Path
import numpy as np, requests,torch as t,torch.nn.functional as F,pyarrow.parquet as pq
from safetensors.torch import load_file
from tokenizers import Tokenizer
t.set_num_threads(2)
gpu=t.cuda.is_available()
dtype=t.float16 if gpu else t.float32
cache=Path('cache') if Path('cache').is_dir() else Path(tempfile.mkdtemp())
out=Path('data') if Path('data').is_dir() else Path('.')
smoke=bool(os.getenv('SMOKE'))
def fetch(url,local):
    p=cache/local
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return p
    for attempt in range(5):
        try:
            with requests.get('https://huggingface.co/'+url,timeout=140,stream=True) as r:
                r.raise_for_status()
                tmp=p.with_suffix('.partial'+str(threading.get_ident()))
                with tmp.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
                tmp.replace(p)
            return p
        except Exception as e:
            print('fetch retry',local,type(e).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sync():
    if gpu:t.cuda.synchronize()
def run_on_devices(worker,jobs):
    count=max(1,t.cuda.device_count())
    def work(i):
        if gpu:t.cuda.set_device(i)
        for j in jobs[i::count]:
            worker(j,'cuda:'+str(i) if gpu else 'cpu')
            if gpu:t.cuda.empty_cache()
    print('devices',count, t.__version__,t.cuda.get_device_name() if gpu else 'cpu',flush=True)
    with cf.ThreadPoolExecutor(count) as pool:list(pool.map(work,range(count)))

def sq(split='train'):
    return pq.read_table(fetch('datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/'+split+'-00000-of-00001.parquet',split+'.parquet')).to_pylist()
def sample(split,n):
    if split in ('learn','dev'):
        rows=sq()
        # Stable, article-disjoint development split within official training set.
        rows=[r for r in rows if (int(hashlib.sha256(r['title'].encode()).hexdigest(),16)%10==0)==(split=='dev')]
    elif split=='test':rows=sq('validation')
    elif split.startswith('x-'):
        lang=split[2:]
        rows=pq.read_table(fetch('datasets/google/xquad/resolve/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/xquad.'+lang+'/validation-00000-of-00001.parquet',split+'.parquet')).to_pylist()
    else:return extra(split,n)
    rows=sorted(rows,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())
    return rows[:n]
def extra(split,n):
    if split.startswith('nq'):
        rows=pq.read_table(fetch('datasets/pminervini/NQ-Swap/resolve/3801dbf037c6f58b0e79246f2a8073ebe5656dad/data/dev-00000-of-00001.parquet','nq.parquet')).to_pylist()
        out=[]
        k={'nq':'org','nqs':'sub'}[split]
        for j,r in enumerate(rows):
            ctx=r[k+'_context'];aa=r[k+'_answer']
            out.append(dict(id='n'+str(j),context=ctx,question=r['question'],answers=dict(text=aa,answer_start=[ctx.find(a) for a in aa])))
    elif split=='sber':
        out=pq.read_table(fetch('datasets/kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/validation-00000-of-00001.parquet','sber.parquet')).to_pylist()
    else: raise KeyError(split)
    return sorted(out,key=lambda x:hashlib.sha256(('bridge041'+str(x['id'])).encode()).digest())[:n]
MODELS={
 'tiny':('HuggingFaceTB/SmolLM2-135M-Instruct','12fd25f77366fa6b3b4b768ec3050bf629380bac',1),
 'raw':('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2',1),
 'qbase':('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987',1),
 'q05':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',1),
 'sm':('HuggingFaceTB/SmolLM2-360M-Instruct','a10cc1512eabd3dde888204e902eca88bddb4951',1),
 'q15':('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306',1),
 'sm17':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674',1),
 'q3':('Qwen/Qwen2.5-3B-Instruct','aa8e72537993ba99e69dfaafa59ed015b17504d1',2),
 'q4':('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554',3),
}
class Decoder:
    def __init__(self,tag,dev):
        self.dev=dev;self.tag=tag
        repo,revision,parts=MODELS[tag]
        path=lambda f:fetch(repo+'/resolve/'+revision+'/'+f,repo.split('/')[1]+'/'+f)
        self.tok=Tokenizer.from_file(str(path('tokenizer.json')))
        cfg=json.loads(path('config.json').read_text())
        self.w={}; self.sha=[]
        for j in range(1,parts+1):
            p=path('model.safetensors' if parts==1 else f'model-{j:05d}-of-{parts:05d}.safetensors')
            self.sha.append(digest(p))
            src=load_file(p)
            for k,v in src.items():
                self.w[k.removeprefix('model.')]=v.to(device=dev,dtype=t.float32 if 'norm' in k else dtype)
            del src
        self.H=cfg['num_attention_heads'];self.K=cfg['num_key_value_heads']
        self.d=cfg.get('head_dim',cfg['hidden_size']//self.H)
        self.L=cfg['num_hidden_layers'];self.eps=cfg['rms_norm_eps']
        self.stop=cfg['eos_token_id']
        freq=1./(cfg['rope_theta']**(t.arange(0,self.d,2,device=dev).float()/self.d))
        angle=t.outer(t.arange(8192,device=dev),freq).repeat(1,2)
        self.cs,self.sn=angle.cos().to(dtype),angle.sin().to(dtype)
        self.E=self.w['embed_tokens.weight'];self.head=self.w.get('lm_head.weight',self.E)
        self.hasq='layers.0.self_attn.q_norm.weight' in self.w
        print('loaded',tag,self.H,self.d,self.L,self.sha,flush=True)
    def norm(self,x,name):
        x=x.float()
        return x*t.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.w[name+'.weight']
    def step(self,ids,ix,record=True,kv=None):
        dev=self.dev
        x=self.E[ids].float()
        B,T,D=x.shape
        ci,cj,qi,qj,end=ix.unbind(1)
        pre=kv is None
        if not pre:
            past,mask,pos=kv
            cs,sn=self.cs[pos][:,None,None],self.sn[pos][:,None,None]
            mask=mask[:,None,None,:]
        else:
            mask=None
            cs,sn=self.cs[:T],self.sn[:T]
            rid=t.arange(B,device=dev)
            p=t.arange(T,device=dev)[None]
            cm=((p>=ci[:,None])&(p<cj[:,None]))[:,None,:]
            qm=((p>=qi[:,None])&(p<=qj[:,None])).float()
            qm=qm/qm.sum(-1,keepdim=True).clamp(min=1)
            ws=[[] for _ in range(4)]
        def rope(q):
            a,b=q.chunk(2,-1)
            return q*cs+t.cat([-b,a],-1)*sn
        def linear(y,n):
            return F.linear(y.to(dtype),self.w[n+'.weight'],self.w.get(n+'.bias'))
        saves=[];features=[]
        for i in range(self.L):
            a=f'layers.{i}.';b=a+'self_attn.'
            z=self.norm(x,a+'input_layernorm')
            def qkv(c):
                v=linear(z,b+c+'_proj').view(B,T,-1,self.d).transpose(1,2)
                if c!='v' and self.hasq:return self.norm(v,b+c+'_norm').to(dtype)
                return v
            q,k,v=rope(qkv('q')),rope(qkv('k')),qkv('v')
            if not pre:
                k=t.cat((past[i][0],k),2);v=t.cat((past[i][1],v),2)
            saves.append((k,v))
            r=self.H//self.K
            kr=k.repeat_interleave(r,1)
            if pre and record:
                # Final prompt query, last word/punctuation of the question, mean question query.
                queries=t.stack([q.transpose(1,2)[rid,end],q.transpose(1,2)[rid,qj],
                                 t.bmm(qm[:,None].to(dtype),q.transpose(1,2).reshape(B,T,-1)).view(B,self.H,self.d)],dim=2)
                scores=(queries@kr.transpose(-1,-2)).float()/math.sqrt(self.d)
                scores=scores.masked_fill(~cm[:,:,None],-1e7)
                group=i*4//self.L
                ws[group].append(scores)
                if (i+1)*4//self.L!=group:
                    scores=t.cat(ws[group],1);ws[group].clear()
                    p0=scores.softmax(-1)
                    # Compare to uniform mass, invariant to document length and head permutation.
                    ln=(cj-ci)[:,None,None,None].float()
                    logp=t.log1p(p0*ln)
                    rel=(scores-scores.amax(-1,keepdim=True)).clamp(-12.,0.)
                    features.extend((logp.mean(1),logp.amax(1),rel.mean(1),rel.amax(1),p0.mean(1).sqrt(),p0.amax(1).sqrt()))
            att=F.scaled_dot_product_attention(q,kr,v.repeat_interleave(r,1),attn_mask=mask,is_causal=pre)
            x=x+linear(att.transpose(1,2).reshape(B,T,self.H*self.d),b+'o_proj').float()
            z=self.norm(x,a+'post_attention_layernorm')
            x=x+linear(F.silu(linear(z,a+'mlp.gate_proj'))*linear(z,a+'mlp.up_proj'),a+'mlp.down_proj').float()
        logit=F.linear(self.norm(x[rid,end] if pre else x[:,0],'norm').to(dtype),self.head).float()
        if features:
            p=logit.log_softmax(-1).gather(1,ids)
            features.extend([p[:,None]])
        return logit,saves,t.cat(features,dim=1).transpose(1,2) if features else None

INSTRUCTION="Answer the question by copying the shortest exact span from the passage. Output only the answer, without explanation."
def encode(m,row):
    ctx=row['context'];question=row['question']
    tk=m.tok
    enc=lambda s:tk.encode(s,add_special_tokens=False).ids
    before=enc('<|im_start|>system\n'+INSTRUCTION+'<|im_end|>\n<|im_start|>user\nPassage:\n')
    body=tk.encode(ctx,add_special_tokens=False)
    sep=enc('\n\nQuestion: ')
    ask=enc(question)
    end=enc('<|im_end|>\n<|im_start|>assistant\n')
    ids=before+body.ids+sep+ask+end
    i=len(before);j=i+len(body.ids);a=j+len(sep)
    return dict(ids=ids,ix=[i,j,a,a+len(ask)-1,len(ids)-1],offsets=body.offsets,uid=row['id'])
def pad(batch,dev):
    T=max(len(x['ids']) for x in batch)
    ids=t.tensor([x['ids']+[0]*(T-len(x['ids'])) for x in batch],device=dev)
    ix=t.tensor([x['ix'] for x in batch],device=dev)
    return ids,ix
@t.inference_mode()
def extract(m,split,n,budget=5250):
    start=time.monotonic();dev=m.dev
    rows=sample(split,n)
    parts=[encode(m,r) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(parts[i]['ids']))
    features=[None]*len(parts); meta=[None]*len(parts)
    j=0
    while j<len(order):
        take=1
        while j+take<len(order) and (take+1)*len(parts[order[j+take]]['ids'])<=budget:take+=1
        sub=order[j:j+take];batch=[parts[i] for i in sub]
        ids,ix=pad(batch,dev)
        logit,kv,f=m.step(ids,ix)
        scores,top=logit.topk(5)
        first=top.cpu().tolist()
        arr=f.half().cpu().numpy()
        assert np.isfinite(arr).all(), (j,m.tag)
        for k,r in enumerate(batch):
            ci,cj=r['ix'][:2];u=sub[k]
            features[u]=arr[k,ci:cj].copy()
            meta[u]=[r['uid'],r['offsets'],first[k],r['ids'][ci:cj]]
        del kv,f,logit
        if j==0 or (j+take)//500>j//500:print('at',m.tag,split,j+take,round(time.monotonic()-start,2),flush=True)
        j+=take
    prefix=m.tag+'-'+split
    import gzip
    np.save(out/(prefix+'.npy'),np.concatenate(features))
    with gzip.open(out/(prefix+'.json.gz'),'wt') as file:json.dump(meta,file)
    print('done extracting',prefix,len(parts),sum(len(f) for f in features),time.monotonic()-start,flush=True)
import gzip
def alternatives(tk,items):
    """Allow a context token as initial token incl. spelling without the leading space."""
    r=[]
    for i in items:
        s=tk.decode([i],skip_special_tokens=False)
        if s.isspace() or not s.startswith(' ') or '�' in s:
            r.append(i);continue
        z=tk.encode(s.lstrip(),add_special_tokens=False).ids
        r.append(z[0] if len(z)==1 else i)
    return r
def generate_batch(m,batch,mode='greedy',limit=32):
    # Right padded prefill and cache. pos counts non-pad tokens.
    dev=m.dev
    ids,ix=pad(batch,dev)
    b,T=ids.shape
    logit,kv,_=m.step(ids,ix,False)
    r=t.arange(b,device=dev)
    pos=ix[:,4]+1
    mask=t.arange(T,device=dev)[None]<pos[:,None]
    stop=m.stop
    if mode=='constrained':
        endids=t.tensor([stop]+m.tok.encode('\n',add_special_tokens=False).ids,device=dev)
        content=(t.arange(T,device=dev)[None]>=ix[:,0,None])&(t.arange(T,device=dev)[None]<ix[:,1,None])
        alt=t.tensor([alternatives(m.tok,it['ids'])+[0]*(T-len(it['ids'])) for it in batch],device=dev)
        valid=content
    done=t.zeros(b,dtype=t.bool,device=dev)
    ans=[]
    for j in range(limit):
        if mode=='greedy':
            word=logit.argmax(1)
        elif mode=='constrained':
            # Select highest scoring continuation of any matching prefix, or EOS.
            v=logit.gather(1,ids).masked_fill(~valid,-t.inf)
            score,k=v.max(1);word=ids[r,k]
            if j==0:
                v2=logit.gather(1,alt).masked_fill(~valid,-t.inf)
                sc2,k2=v2.max(1)
                word=t.where(sc2>score,alt[r,k2],word)
                valid=valid&((ids==word[:,None])|(alt==word[:,None]))
            else:
                word=t.where(logit.index_select(1,endids).amax(1)>=score,stop,word)
                valid=valid&(ids==word[:,None])
            valid=valid.roll(1,dims=1)&content
        word=t.where(done,stop,word)
        ans.append(word)
        done=done|(word==stop)|(word==198)
        if done.all().item() or j+1==limit:break
        mask=F.pad(mask,(0,1),value=True)
        logit,kv,_=m.step(word[:,None],ix,False,(kv,mask,pos))
        pos+=1
    return [s[:s.index(stop)] if stop in s else s for s in t.stack(ans,dim=1).cpu().tolist()]
@t.inference_mode()
def generate(m,split,n,mode,budget=5600,limit=32):
    rows=sample(split,n)
    parts=[encode(m,r) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(parts[i]['ids']))
    pred=[None]*len(parts);t0=time.monotonic()
    j=0
    while j<len(order):
        take=1
        while j+take<len(order) and (take+1)*len(parts[order[j+take]]['ids'])<=budget:take+=1
        sub=order[j:j+take];batch=[parts[i] for i in sub]
        outputs=generate_batch(m,batch,mode,limit)
        for k,r in enumerate(batch):
            pred[sub[k]]=[r['uid'],m.tok.decode(outputs[k],skip_special_tokens=True),outputs[k]]
        if j==0 or (j+take)//300>j//300:print('at',m.tag,mode,split,j+take,round(time.monotonic()-t0,2),flush=True)
        j+=take
    prefix=m.tag+'-'+split+'-'+mode
    with gzip.open(out/(prefix+'.json.gz'),'wt') as file:json.dump(pred,file,ensure_ascii=False)
    print('done generating',prefix,len(parts),sum(len(f[-1]) for f in pred),time.monotonic()-t0,flush=True)
"""One prefill computes features and native logits. Decode the same batch twice starting from that state."""
import collections
def altgrid(m,batch,ids):
    seq=[item['ids'] for item in batch]
    if not hasattr(m,'alternatives'):m.alternatives={}
    book=m.alternatives
    need=list(set(tok for s in seq for tok in s if tok not in book))
    book.update(zip(need,alternatives(m.tok,need)))
    return t.tensor([[book[x] for x in s]+[0]*(ids.size(1)-len(s)) for s in seq],device=m.dev)
def continue_cache(m,ids,ix,alt,kv,logit,mode,limit):
    dev=m.dev
    b,T=ids.shape
    r=t.arange(b,device=dev)
    pos=ix[:,4]+1
    mask=t.arange(T,device=dev)[None]<pos[:,None]
    stop=m.stop
    if mode=='constrained':
        endids=t.tensor([stop]+m.tok.encode('\n',add_special_tokens=False).ids,device=dev)
        content=(t.arange(T,device=dev)[None]>=ix[:,0,None])&(t.arange(T,device=dev)[None]<ix[:,1,None])
        valid=content
    done=t.zeros(b,dtype=t.bool,device=dev)
    ans=[]
    for j in range(limit):
        if mode=='greedy':
            word=logit.argmax(1)
        elif mode=='constrained':
            v=logit.gather(1,ids).masked_fill(~valid,-t.inf)
            score,k=v.max(1);word=ids[r,k]
            if j==0:
                v2=logit.gather(1,alt).masked_fill(~valid,-t.inf)
                sc2,k2=v2.max(1)
                word=t.where(sc2>score,alt[r,k2],word)
                valid=valid&((ids==word[:,None])|(alt==word[:,None]))
            else:
                word=t.where(logit.index_select(1,endids).amax(1)>=score,stop,word)
                valid=valid&(ids==word[:,None])
            valid=valid.roll(1,dims=1)&content
        word=t.where(done,stop,word)
        ans.append(word)
        done=done|(word==stop)|(word==198)
        if done.all().item() or j+1==limit:break
        mask=F.pad(mask,(0,1),value=True)
        logit,kv,_=m.step(word[:,None],ix,False,(kv,mask,pos))
        pos+=1
    return [s[:s.index(stop)] if stop in s else s for s in t.stack(ans,dim=1).cpu().tolist()]
@t.inference_mode()
def measure(m,split,n,budget=4750,modes=('greedy','constrained'),limit=32,writer=None):
    t0=time.monotonic();dev=m.dev
    rows=sample(split,n)
    parts=[encode(m,r) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(parts[i]['ids']))
    print(m.tag,split,len(order),'max',len(parts[order[-1]]['ids']),flush=True)
    features=[None]*len(parts); meta=[None]*len(parts)
    pred={k:[None]*len(parts) for k in modes}
    cost=collections.defaultdict(float)
    j=0
    while j<len(order):
        take=1
        while j+take<len(order) and (take+1)*len(parts[order[j+take]]['ids'])<=budget:take+=1
        sub=order[j:j+take];batch=[parts[i] for i in sub]
        ids,ix=pad(batch,dev)
        alt=altgrid(m,batch,ids)
        sync();start=time.monotonic()
        logit,kv,f=m.step(ids,ix)
        sync();cost['prefill_with_features']+=time.monotonic()-start
        lp=logit.log_softmax(-1)
        var=lp.gather(1,alt).masked_fill(alt==ids,-t.inf)
        enhanced=t.logaddexp(lp.gather(1,ids),var)
        f=t.cat([f,enhanced.unsqueeze(-1)],-1)
        first=logit.topk(5).indices.cpu().tolist()
        arr=f.half().cpu().numpy()
        assert np.isfinite(arr).all(), (j,m.tag)
        for k,r in enumerate(batch):
            ci,cj=r['ix'][:2];u=sub[k]
            features[u]=arr[k,ci:cj].copy()
            meta[u]=[r['uid'],r['offsets'],first[k],r['ids'][ci:cj],alt[k,ci:cj].cpu().tolist()]
        for mode in modes:
            sync();start=time.monotonic()
            outputs=continue_cache(m,ids,ix,alt,kv,logit,mode,limit)
            sync();cost[mode]+=time.monotonic()-start
            for k,r in enumerate(batch):
                pred[mode][sub[k]]=[r['uid'],m.tok.decode(outputs[k],skip_special_tokens=True),outputs[k]]
        del kv,f,logit
        if j==0 or (j+take)//300>j//300:print('at',m.tag,split,j+take,round(time.monotonic()-t0,2),flush=True)
        j+=take
    prefix=m.tag+'-'+split
    if writer is not None:writer(m.tag,split,meta,features)
    else:
        np.save(out/(prefix+'.npy'),np.concatenate(features))
        with gzip.open(out/(prefix+'.json.gz'),'wt') as file:json.dump(meta,file)
    for k in modes:
        with gzip.open(out/(prefix+'-'+k+'.json.gz'),'wt') as file:json.dump(pred[k],file,ensure_ascii=False)
    (out/(prefix+'-time.json')).write_text(json.dumps(dict(gpu=t.cuda.get_device_name() if gpu else 'cpu',weights=m.sha,rows=len(parts),cost=cost)))
    print('done',prefix,len(parts),sum(len(f) for f in features),time.monotonic()-t0,dict(cost),flush=True)
# Two human-written demonstrations, no SQuAD or NQ text.
def encode(m,row):
    ctx=row['context'];question=row['question']
    tk=m.tok
    enc=lambda s:tk.encode(s,add_special_tokens=False).ids
    before=enc("Read each passage and answer the question using the exact words of the passage.\n\nPassage: The festival started in Palermo and ended in Bari.\nQuestion: Where did the festival begin?\nAnswer: Palermo\n\nPassage: John keeps a photograph of the old railway station.\nQuestion: What does the photo show?\nAnswer: the old railway station\n\nPassage:")
    body=tk.encode(" "+ctx,add_special_tokens=False)
    sep=enc('\nQuestion:')
    ask=enc(' '+question)
    end=enc('\nAnswer:')
    ids=before+body.ids+sep+ask+end
    i=len(before);j=i+len(body.ids);a=j+len(sep)
    return dict(ids=ids,ix=[i,j,a,a+len(ask)-1,len(ids)-1],offsets=[(max(0,l-1),max(0,r-1)) for l,r in body.offsets],uid=row['id'])
if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,t.backends.cpu.get_cpu_capability(),flush=True)
    m=Decoder('raw','cpu')
    measure(m,'dev',600,3000)
    measure(m,'test',512,3000)
    measure(m,'learn',1024,3000,modes=())
