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
