"""DH. A genuine stochastic draft model and a full vocabulary target,
evaluated by exact summation over the draft probabilities.
"""
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,forward,top,
                             np,rt,gzip,Path,time,json,sys,gc,random)
from intsafe.residual import analyze,norm
from intsafe.prefix import rewrite_window
from intsafe.ragged import ragged
from intsafe.decoder_staged import trim,write
def run(dest,root='AUTO',start=352,n=96,target='medium'):
    if root=='AUTO':root=None
    start,n=int(start),int(n)
    path=Path(dest).resolve();path.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    def log(*a):print('DH',*a,clock(),flush=True)
    small,scfg,st,ss,blob=inputs('smol',start,n,root)
    draft=session(blob,True,1);de=blank(draft,scfg)
    del blob;trim()
    model,cfg,tok,items,blob=inputs(target,start,n,root)
    assert model['files']['tokenizer.json'][2]==small['files']['tokenizer.json'][2] and ss==items
    log('loaded drafts',len(items))
    code,meta=rewrite_window(blob,2)
    graph,alignment=ragged(code,2,True,True)
    del code;trim()
    base=session(blob,True,1);base_empty=blank(base,cfg)
    del blob;trim()
    fixed=session(graph,True,1);gh=sha(graph)
    del graph;trim()
    log('aligned',gh)
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=model,proposal=small,aligned=gh,transform=meta,attention=alignment,
              start=start,count=n,tag=target,setup=clock(),runs=[])
    if path.exists():
        old=json.loads(gzip.decompress(path.read_bytes()))
        for k in ('cpu','version','model','proposal','aligned','start','count','tag'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock()
        write(path,data)
    def hashes(rows):return [sha(u.tobytes()) for u in rows]
    for j,(doc,ids) in enumerate(items):
        if j<len(data['runs']):
            assert data['runs'][j]['document']==doc
            continue
        scores,C,_=forward(base,base_empty,ids[:32],True)
        a=int(scores[-1].argmax());pre=state_hash(C)
        ref,_,_=forward(base,C,[a])
        dr,_,_=forward(draft,de,ids[:32]+[a])
        prop=dr[-1];ps=ref[0]
        assert len(prop)==len(ps)==scfg['vocab_size']==cfg['vocab_size']
        idx=top(prop,3)
        w=norm(prop[idx]);p=norm(ps)
        row=dict(document=doc,digest=pre,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),a=a,
                 vocab=len(p),offered=idx,q=w.tolist(),step=record(ps),draft=record(prop),
                 draft_logits=prop[idx].tolist(),special=a in tok.get_added_tokens_decoder(),arms={})
        for arm,net in ([('aligned',fixed),('base',base)][::(-1 if j%2 else 1)]):
            raw=np.stack([forward(net,C,[a,b])[0][0] for b in idx])
            assert state_hash(C)==pre
            H=hashes(raw)
            out=analyze(p,norm(raw),idx,w)
            out.update(hashes=H,step_equal=sum(h==row['step']['hash'] for h in H),
                       drift=len(set(H))>1)
            row['arms'][arm]=out
            if j<2:
                rev=[forward(net,C,[a,b])[0][0] for b in idx[::-1]]
                assert hashes(rev)[::-1]==H and state_hash(C)==pre
                out['repeated']=True
        data['runs'].append(row)
        if j<3 or (j+1)%4==0:
            allrows=data['runs']
            drift=[r['arms']['base']['tv'] for r in allrows]
            log(j+1,'TV median/max',round(float(np.median(drift)),5),round(max(drift),5),
                'hull>.01',sum(r['arms']['base']['hull']['lower']>.01 for r in allrows),
                'aligned drift',sum(r['arms']['aligned']['step_equal']!=3 for r in allrows))
            checkpoint()
    data['complete']=True;checkpoint();log('done')
if __name__=='__main__':run(*sys.argv[1:])
