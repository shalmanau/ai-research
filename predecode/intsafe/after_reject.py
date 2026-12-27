"""DB. Test causal influence of a discarded proposal through surviving key/value rows.
Never re-use speculative entries past the accepted prefix. Compare identical visible output.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,score,top,forward,
                             rewrite_window,np,rt,gzip,Path,time,json,sys,gc)
def cropped(z,C):
    # Check every byte of the input cache independently of the fresh token.
    out={}
    assert sorted(z)==sorted(C)
    for k,v in z.items():
        assert v.shape[2]==C[k].shape[2]+2
        assert np.array_equal(v[:,:,:-2].view('u4'),C[k].view('u4'))
        out[k]=v[:,:,:-1].copy()
    return out
def restore(offer,actual):
    assert set(offer)==set(actual)
    result={k:np.concatenate((v[:,:,:-1],actual[k][:,:,-1:]),axis=2) for k,v in offer.items()}
    assert state_hash(result)==state_hash(actual)
    return result
def compare_caches(c,d):
    diffs=[]
    for k,x in sorted(c.items(),key=lambda z:(int(z[0].split('.')[1]),z[0])):
        y=d[k]
        assert np.array_equal(x[:,:,:-1].view('u4'),y[:,:,:-1].view('u4'))
        u=x[:,:,-1];v=y[:,:,-1]
        diffs.append([k,int(np.count_nonzero(u.view('u4')!=v.view('u4'))),float(abs(u-v).max())])
    first=next((k for k,d,_ in diffs if d),None)
    return dict(maximum=max(x[2] for x in diffs),changed=sum(x[1] for x in diffs),first=first,
                layers=[x[1] for x in diffs],length=next(iter(c.values())).shape[2])
def check(net,proposal,C,a,b,c,r,cache):
    result=[];K=[]
    for q in (b,c):
        f,z,elapsed=forward(proposal,C,[a,q],True)
        trimmed=cropped(z,C)
        K.append(trimmed)
        result.append(dict(query=q,pred=record(f[0]),kv=state_hash(trimmed),time=elapsed))
    u,v=K
    ok=all(z['pred']['token']==r and r!=z['query'] for z in result)
    rec=dict(trials=result,eligible=ok,retained=compare_caches(u,v),from_clean=[compare_caches(k,cache)['changed'] for k in K])
    if not ok:return rec
    # Hold the correction fixed. The proposed second token was dropped. Every
    # subsequent model call takes only one new token and the current cache.
    x=r;steps=[]
    for t in range(4):
        left,u,tl=forward(net,u,[x],True)
        right,v,tr=forward(net,v,[x],True)
        l=record(left[0]);j=score(right[0],left[0])
        steps.append(dict(word=x,left=l,right=j,seconds=[tl,tr]))
        if l['token']!=j['token']:break
        x=l['token']
    rec['steps']=steps
    rec['changed']=steps[-1]['left']['token']!=steps[-1]['right']['token']
    # Restore a only, not the entire cache. Verify downstream equality on the two paths.
    rec['reset']=[]
    for k in K:
        repaired=restore(k,cache)
        out,_,elapsed=forward(net,repaired,[r],True)
        rec['reset'].append(record(out[0]))
    assert rec['reset'][0]==rec['reset'][1]
    return rec
def go(dest,tag='smol',offset=32,n=96,root='AUTO',threads=1,control=1):
    if root=='AUTO':root=None
    offset,n,threads,control=map(int,(offset,n,threads,control))
    t0=time.monotonic();dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model')
    base=session(blob,True,threads)
    empty=blank(base,cfg)
    models={'base':base}
    setup={}
    if control:
        code,setup=rewrite_window(blob,2)
        models['local']=session(code,True,threads)
        del code
    del blob;gc.collect()
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=offset,count=n,flag=True,runs=[],complete=False,threads=threads,setup=setup,
        extra_ids=sorted(tok.get_added_tokens_decoder().keys()))
    log('ready')
    def save():
        d['seconds']=clock()
        tmp=dest.with_suffix('.partial')
        b=json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
        tmp.write_bytes(gzip.compress(b,mtime=0));tmp.replace(dest)
    for num,(i,ids) in enumerate(items):
        z,C,tpre=forward(base,empty,ids[:32],True)
        a=int(z[-1].argmax());pre=state_hash(C)
        u,cache,spent=forward(base,C,[a],True)
        r,b,c=top(u[0])
        assert r==int(u[0].argmax()) and len({r,b,c})==3
        rec=dict(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),digest=pre,
                 a=a,r=r,b=b,c=c,clean=state_hash(cache),arms={},serial=record(u[0]),times=[tpre,spent],
                 names=[tok.decode([j],skip_special_tokens=False) for j in (a,r,b,c)])
        for k,proposal in models.items():
            w=check(base,proposal,C,a,b,c,r,cache)
            if w.get('changed'):
                rep=check(base,proposal,C,a,c,b,r,cache)
                w['reversed']=dict(tests=[z['pred']['hash'] for z in rep['trials']],kv=[z['kv'] for z in rep['trials']],
                  out=[[z['left']['hash'],z['right']['hash']] for z in rep['steps']])
                assert w['reversed']['tests']==[z['pred']['hash'] for z in w['trials']][::-1]
                assert w['reversed']['kv']==[z['kv'] for z in w['trials']][::-1]
                assert w['reversed']['out']==[[z['right']['hash'],z['left']['hash']] for z in w['steps']]
                w['words']=[tok.decode([z['left']['token']],skip_special_tokens=False) for z in w['steps']]
                w['other']=tok.decode([w['steps'][-1]['right']['token']],skip_special_tokens=False)
            rec['arms'][k]=w
        assert state_hash(C)==pre
        d['runs'].append(rec)
        if num<2 or not (num+1)%8:
            log('row',num+1,'eligible/different cache/changed output',[(key,
                 sum(q['arms'][key]['eligible'] for q in d['runs']),
                 sum(q['arms'][key]['retained']['changed']!=0 for q in d['runs']),
                 sum(q['arms'][key].get('changed',False) for q in d['runs'])) for key in models])
            save()
    d['complete']=True;save();log('done')
if __name__=='__main__':go(*sys.argv[1:])
