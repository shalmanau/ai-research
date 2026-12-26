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
        done=done|(word==stop)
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
