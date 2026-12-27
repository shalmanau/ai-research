"""DI. Acceptance alone can contradict the intended target distribution.
Both model distributions have full vocabulary support; 8 is a diagnostic budget.
"""
from pathlib import Path
import numpy as np
import gzip,json,sys,time
from intsafe.residual import norm
from intsafe.decoder import (inputs,cpu_meta,sha,state_hash,session,blank,record,forward,top,rt)
from intsafe.decoder_staged import trim,write
from intsafe.prefix import rewrite_window
from intsafe.ragged import ragged
def audit(qlog,plog,Klog,idx,T):
    q,p=norm(qlog.astype('d')/T),norm(plog.astype('d')/T)
    K=norm(Klog.astype('d')/T)
    at=K[np.arange(len(idx)),idx]
    mass=np.minimum(q[idx],at)
    deficit=q[idx]-mass
    excess=np.maximum(0,K-q)
    part=(deficit/excess.sum(1))@excess
    part[idx]+=mass
    assert np.isfinite(part).all() and abs(part.sum()-q[idx].sum())<1e-12
    a=float(np.maximum(0,mass-p[idx]).sum())
    b=float(np.maximum(0,part-p).sum())
    assert b>=a-1e-12
    m=part>p
    return dict(T=T,q=q[idx].tolist(),p=p[idx].tolist(),diagonal=at.tolist(),accepted=mass.tolist(),
                lower=a,higher=b,upper=min(1.,b+1.-float(part.sum())),covered=float(q[idx].sum()),
                event_n=int(m.sum()),under_p=float(p[m].sum()),dual=float(part[m].sum()),
                overlap=excess.sum(1).tolist(),partial_raw=part[idx].tolist())
def run(dest,root='AUTO',n=192,dh='data/dhlocal/dh-medium.json.gz'):
    n=int(n);offset=448
    if root=='AUTO':root=None
    dest=Path(dest).resolve();dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    def log(*a):print('DI',*a,clock(),flush=True)
    small,scfg,st,ss,blob=inputs('smol',0,offset+n,root)
    draft=session(blob,True,1);de=blank(draft,scfg)
    del blob;trim()
    model,cfg,tok,items,blob=inputs('medium',0,offset+n,root)
    assert model['files']['tokenizer.json'][1:]==small['files']['tokenizer.json'][1:] and ss==items
    log('tokenizers agree',n)
    code,meta=rewrite_window(blob,2)
    graph,alignment=ragged(code,2,True,True)
    del code;trim()
    base=session(blob,True,1);base_empty=blank(base,cfg)
    del blob;trim()
    fixed=session(graph,True,1);gh=sha(graph)
    del graph;trim()
    log('built',gh)
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=model,proposal=small,aligned=gh,transform=meta,attention=alignment,
              start=offset,count=n,tag='medium',setup=clock(),runs=[])
    if dest.exists():
        old=json.loads(gzip.decompress(dest.read_bytes()))
        for k in ('cpu','version','model','proposal','aligned','start','count','tag'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock()
        write(dest,data)
    def prep(j,style='full'):
        doc,ids=items[j]
        scores,C,_=forward(base,base_empty,ids[:32],True)
        a=int(scores[-1].argmax());pre=state_hash(C)
        ref,_,_=forward(base,C,[a])
        if style=='three':
            dr=forward(draft,de,ids[:32]+[a])[0]
        else:
            dkv=forward(draft,de,ids[:32],True)[1]
            dr=forward(draft,dkv,[a])[0]
        prop=dr[-1];ps=ref[0]
        assert len(prop)==len(ps)==scfg['vocab_size']==cfg['vocab_size']
        return C,a,pre,prop,ps
    def lossless(stage,row):
        j=next(i for i,t in enumerate(items) if t[0]==row['document'])
        C,a,pre,prop,ps=prep(j,stage)
        assert a==row['a'] and pre==row['digest']
        assert record(prop)==row['draft'] and record(ps)==row['step']
        ids=row['offered']
        assert top(prop,len(ids))==ids
        rows=np.stack([forward(base,C,[a,b])[0][0] for b in ids[::-1]])[::-1].copy()
        other=[forward(fixed,C,[a,b])[0][0] for b in ids[::-1]][::-1]
        assert state_hash(C)==pre
        r=row if stage=='full' else row['arms']['base']
        assert [sha(y.tobytes()) for y in rows]==r['hashes']
        matches=[sha(y.tobytes())==row['step']['hash'] for y in other]
        expected=row['equal'] if stage=='full' else row['arms']['aligned']['step_equal']
        assert sum(matches)==expected
        filename='di-evidence-'+stage+'.npz'
        path=dest.parent/filename
        np.savez_compressed(path,document=np.int64(row['document']),offered=np.asarray(ids,dtype='<i4'),q=prop,p=ps,K=rows)
        stamp=dict(file=filename,sha=sha(path.read_bytes()),document=row['document'],size=path.stat().st_size)
        log('evidence',stamp)
        return stamp
    if dh!='NONE':
        prior=json.load(gzip.open(dh))
        assert prior['complete'] and prior['aligned']==gh and prior['cpu']==data['cpu']
        z=next(r for r in prior['runs'] if r['document']==2013)
        data['three']=lossless('three',z)
    temps=[1.,.8,.5]
    for j in range(n):
        doc,ids=items[offset+j]
        if j<len(data['runs']):
            assert data['runs'][j]['document']==doc
            continue
        C,a,pre,prop,ps=prep(offset+j)
        idx=top(prop,8)
        row=dict(document=doc,digest=pre,ids_digest=sha(np.asarray(ids,dtype='<i4').tobytes()),a=a,
                 vocab=len(ps),offered=idx,step=record(ps),draft=record(prop),special=a in tok.get_added_tokens_decoder(),
                 any_special=any(b in tok.get_added_tokens_decoder() for b in idx))
        # The same immutable C is used for all 16 calls; alternate the order of the arms.
        results={}
        for arm,net in [('base',base),('fixed',fixed)][::(-1 if j%2 else 1)]:
            results[arm]=np.stack([forward(net,C,[a,b])[0][0] for b in idx])
            assert state_hash(C)==pre
        row['hashes']=[sha(x.tobytes()) for x in results['base']]
        row['fixed']=[sha(x.tobytes()) for x in results['fixed']]
        row['equal']=sum(h==row['step']['hash'] for h in row['fixed'])
        row['stats']=[audit(prop,ps,results['base'],idx,t) for t in temps]
        if row['equal']==len(idx):
            row['clean']=[0.]*len(temps)
        else:
            row['clean']=[audit(prop,ps,results['fixed'],idx,t)['lower'] for t in temps]
        data['runs'].append(row)
        if j<3 or (j+1)%8==0:
            allrows=data['runs']
            drift=[r['stats'][0]['lower'] for r in allrows]
            log(j+1,'L median/max',round(float(np.median(drift)),5),round(max(drift),5),
                'above .01',sum(x>.01 for x in drift),'aligned drift',sum(r['equal']!=8 for r in allrows))
            checkpoint()
    best=max(data['runs'],key=lambda x:x['stats'][0]['lower'])
    data['full']=lossless('full',best)
    data['complete']=True;checkpoint();log('done')
if __name__=='__main__':run(*sys.argv[1:])
