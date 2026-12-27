"""DE. Count genuinely different visible continuations after *one* rejected word.
The candidate sequence below was fixed before the first run. First 32 singletons are used.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,forward,
                             np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.decoder_staged import trim,write
from intsafe.after_reject import cropped,restore
from collections import Counter
import math
WORDS='the of and to a in is it that was for on are as with his they at be this have from or one had by word but not what all were we when your can said there use each which she do how their if will up other about'.split()
def main(dest,tag='smol',offset=320,n=32,root='AUTO',threads=1):
    n,offset,threads=map(int,(n,offset,threads))
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    if root=='AUTO':root=None
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,4)
    def log(*a):print(tag,*a,clock(),flush=True)
    item,cfg,tok,items,blob=inputs(tag,offset,n,root)
    log('model')
    net=session(blob,True,threads)
    del blob;trim()
    empty=blank(net,cfg)
    eps=cfg.get('eos_token_id',[])
    if not isinstance(eps,list):eps=[eps]
    candidates=[]
    for word in WORDS:
        ids=tok.encode(' '+word,add_special_tokens=False).ids
        if len(ids)==1:candidates.append(ids[0])
        if len(candidates)==32:break
    assert len(set(candidates))==32
    d=dict(tag=tag,cpu=cpu_meta(),version=rt.__version__,seconds=clock(),model=item,
        start=offset,count=n,flag=True,runs=[],complete=False,threads=threads,special=sorted(tok.get_added_tokens_decoder()),
        candidates=candidates,names=[tok.decode([x]) for x in candidates],eos=eps)
    log('ready')
    prev=0
    if dest.exists():
        p=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('tag','cpu','model','version','threads','start','count','candidates','names','eos'):assert p[k]==d[k]
        d['runs']=p['runs'];prev=p['seconds']
    def save():d['seconds']=clock()+prev;write(dest,d)
    def continuation(cache,r):
        hist=[];x=r;cost=0
        for t in range(8):
            z,cache,s=forward(net,cache,[x],True)
            cost+=s;o=record(z[0]);x=o['token'];hist.append(o)
        return hist,cost
    def paths(tokens):
        seq=[];raw=[];visible=[]
        for t in tokens:
            seq.append(t)
            raw.append(sha(tok.decode(seq,skip_special_tokens=False).encode()))
            if t not in eps and not set(eps)&set(seq):
                visible.append(sha(tok.decode(seq,skip_special_tokens=True).encode()))
            else:visible.append(visible[-1] if visible else sha(b''))
        return raw,visible
    for num,(i,ids) in enumerate(items):
        if num<len(d['runs']):continue
        z,C,tpre=forward(net,empty,ids[:32],True)
        a=int(z[-1].argmax());pre=state_hash(C)
        u,K,t=forward(net,C,[a],True);r=int(u[0].argmax())
        clean=state_hash(K);ref,cost=continuation(K,r)
        rec=dict(document=i,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),prefill=tpre,reference=t,a=a,r=r,
                 digest=pre,serial=record(u[0]),kv=clean,ref=ref,ref_seconds=cost,offers=[],checks=[])
        def trial(b,reset=False):
            f,Q,dt=forward(net,C,[a,b],True)
            keep=cropped(Q,C);pred=record(f[0])
            offer=dict(b=b,pred=pred,kv=state_hash(keep),eligible=b!=r and pred['token']==r)
            if not offer['eligible']:return offer,dt
            hist,spent=continuation(keep,r)
            y=[s['token'] for s in hist];raw,visible=paths(y)
            offer.update(next=hist,raw=raw,visible=visible)
            if reset:
                repaired=restore(keep,K);rr,spent2=continuation(repaired,r)
                assert rr==ref and state_hash(repaired)==clean
                rec['checks'].append(dict(b=b,kv=offer['kv'],outputs=[v['hash'] for v in hist],
                    repaired=[v['hash'] for v in rr],seconds=dt+spent+spent2))
            return offer,dt+spent
        for b in candidates:
            out,dt=trial(b)
            rec['offers'].append(dict(**out,seconds=dt))
        good=[v for v in rec['offers'] if v['eligible']]
        # Repeat representatives from different visible branches in reverse order.
        selected=[];seen=set()
        for v in good:
            if v['visible'][-1] not in seen:
                selected.append(v);seen.add(v['visible'][-1])
            if len(selected)==3:break
        for v in good:
            if len(selected)>=3:break
            if v not in selected:selected.append(v)
        for v in selected[::-1]:
            new,_=trial(v['b'],True)
            assert new=={k:q for k,q in v.items() if k!='seconds'}
        assert state_hash(C)==pre and state_hash(K)==clean
        d['runs'].append(rec)
        log('row',num+1,'eligible',len(good),'distinct',*[len(set(v['visible'][j] for v in good)) for j in (0,1,3,7)])
        save()
    d['complete']=True;save();log('done')
if __name__=='__main__':main(*sys.argv[1:])
