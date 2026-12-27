"""DC. One-pass causal verification of eight tokens on new documents.
Compare every bit of every logit, and every element of the returned KV cache.
Use interleaved calls for cost comparisons, excluding graph setup and prefill.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,score,forward,
                             rewrite_window,np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.ragged import ragged
from intsafe.decoder_staged import trim,write
def mismatch(x,y):
    assert x.shape==y.shape
    return int(np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32)))
def delta(A,B,common=None):
    assert sorted(A)==sorted(B)
    def take(m,k):return m[k] if common is None else m[k][:,:,:common,:]
    rows={k:mismatch(take(A,k),take(B,k)) for k in sorted(A)}
    return sum(rows.values()),sum(take(A,k).size for k in A)
def sequence(net,C,a):
    x=a;elapsed=[];u=[];K=C
    for _ in range(8):
        v,K,t=forward(net,K,[x],True)
        x=int(v[0].argmax());u.append(v[0]);elapsed.append(t)
    return u,K,elapsed
def examine(net,C,y,refs,KV,ids):
    u,M,t=forward(net,C,y,True)
    v,W,alt=forward(net,C,[y[0]]+ids[32:39],True)
    diff,n=delta(M,KV);cross,n0=delta(M,W,33)
    assert delta(M,C,32)[0]==delta(W,C,32)[0]==0
    return dict(seconds=t,alternate_seconds=alt,
                oracle=[score(a,b) for a,b in zip(u,refs)],alternative=score(v[0],u[0]),
                logit_count=u.size,logit_changed=sum(mismatch(a,b) for a,b in zip(u,refs)),
                kv=state_hash(M),kv_count=n,kv_changed=diff,cross_kv_changed=cross,
                cross_kv_count=n0,cross_logit_changed=mismatch(u[0],v[0]))
def main(dest,tag='smol',offset=224,n=96,head=1,root='AUTO',threads=1,extra='local'):
    n,offset,head,threads=map(int,(n,offset,head,threads))
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    if root=='AUTO':root=None
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,head,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model')
    main=session(blob,True,threads)
    empty=blank(main,cfg)
    models=dict(base=main)
    code,meta=rewrite_window(blob,8)
    del blob;trim()
    graph,detail=ragged(code,8,bool(head),True)
    trim()
    log('built',meta['matmuls'],detail)
    h=sha(graph)
    models['aligned']=session(graph,True,threads)
    del graph;trim()
    log('aligned ready')
    if extra=='local':
        models['local']=session(code,True,threads)
    del code;trim()
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=offset,count=n,flag=True,runs=[],complete=False,threads=threads,special=sorted(tok.get_added_tokens_decoder()),
        setup=dict(**meta,**detail,g_hash=h,init=clock()))
    log('ready')
    prev=0
    if dest.exists():
        r=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('tag','cpu','model','version','threads','start','count'):assert r[k]==d[k]
        assert r['setup']['g_hash']==h
        d['runs']=r['runs'];prev=r['seconds']
    def save():
        d['seconds']=clock()+prev;write(dest,d)
    for num,(i,ids) in enumerate(items):
        if num<len(d['runs']):continue
        z,C,tpre=forward(main,empty,ids[:32],True)
        a=int(z[-1].argmax());pre=state_hash(C)
        ref,K,elapsed=sequence(main,C,a)
        y=[a]+[int(u.argmax()) for u in ref[:-1]]
        order=list(models);random.Random(117211+i).shuffle(order)
        rec=dict(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),prefill=tpre,reference=elapsed,a=a,
                 digest=pre,serial=[record(x) for x in ref],kv=state_hash(K),order=order,arms={})
        for key in order:
            rec['arms'][key]=examine(models[key],C,y,ref,K,ids)
        assert state_hash(C)==pre
        d['runs'].append(rec)
        if num<3 or not (num+1)%8:
            stats={}
            for key in order:
                def seq():return ((s,s['arms'][key]) for s in d['runs'])
                stats[key]=[sum(any(o['token']!=r['token'] for o,r in zip(q['oracle'][:7],s['serial'][:7])) for s,q in seq()),
                            sum(q['logit_changed'] for s,q in seq()),sum(q['kv_changed'] for s,q in seq()),
                            sum(o['linf']>1e-3 for s,q in seq() for o in q['oracle']),
                            sum(q['cross_logit_changed'] for s,q in seq())]
            log('row',num+1,'reject/logit/KV/large/suffix',stats);save()
    d['complete']=True;save();log('done')
if __name__=='__main__':main(*sys.argv[1:])
