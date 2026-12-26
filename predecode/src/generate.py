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
        done=done|(word==stop)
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
