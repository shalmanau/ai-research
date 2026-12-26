"""Advance position zero before the first exchange. Fixed 455M LM, full-vocabulary readout."""
import os,sys,resource,hashlib,time,csv,json,importlib.metadata as md
from pathlib import Path
import numpy as np
import torch as t
from family import BaseLoop,REVISIONS
from panel import matrix
from texts import tokens,corpus,data
from source import sha,get
K=(7,8,9)
REPORT=('agree','accuracy','nll','kl')
T=128
PRESET=('native','hstart','temp','contrast','turn','scale','blend','second','rest','all','foreign','mean','bias')
SECONDARY=('second','rest','all','scale','turn','foreign','mean','bias')
def digest(u):
    return hashlib.sha256(np.asarray(u,dtype='<i8').tobytes()).hexdigest()
def write(rows,dest):
    with dest.open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def sample(m,key,n=48,b=48,T=T):
    # The first stream matches native.texts.tokens. Every extra block is disjoint from all earlier blocks.
    raw=[];record=[];clusters=[];title=-1
    for i,s in corpus(key):
        if key=='news':title=i
        elif s.strip().startswith('=') and s.strip().endswith('=') and s.count('=')==2:title=i
        v=m.tok.encode(s,add_special_tokens=False).ids
        raw.extend(v);record.extend([i]*len(v));clusters.extend([title]*len(v))
        if b==0 and len(raw)>=n*T:break
    u=np.asarray(raw[:n*T],dtype=np.int64).reshape(n,T)
    assert np.array_equal(u,tokens(m,key,n,T))
    r=np.asarray(record,dtype=np.int64);c=np.asarray(clusters,dtype=np.int64)
    def package(start):
        idx=start[:,None]+np.arange(T)[None]
        return dict(ids=np.asarray(raw,dtype=np.int64)[idx],offsets=start,rows=r[idx],clusters=c[idx])
    batches={key:package(np.arange(n)*T)}
    if b:
        gen=np.random.default_rng(59127)
        # Exclude every document already in the chronological sample; reset at WikiText article boundaries.
        used=set(c[:n*T].tolist())
        if key=='test':
            idx=[]
            for cid in np.unique(c):
                if cid in used:continue
                q=np.flatnonzero(c==cid)
                if len(q)<T:continue
                assert q[-1]-q[0]+1==len(q)
                idx.append(int(gen.integers(q[0],q[-1]-T+2)))
            starts=gen.permutation(np.array(idx,dtype=np.int64))[:b]
        else:
            assert key=='news'
            # Consecutive news records as in the main panel. No article has tokens in two windows.
            idx=[];j=n*T;size=len(c)
            while j+T<size:
                while j<size and c[j]==c[j-1]:j+=1
                if j+T>size:break
                start=j+int(gen.integers(16))
                if start+T>size:break
                idx.append(start);j=start+T
            starts=gen.permutation(np.array(idx,dtype=np.int64))[:b]
        assert len(starts)>0
        z=package(starts)
        for mask in z['clusters']:
            q=set(mask.tolist())
            assert not q&used
            used|=q
        batches[key+'_extra']=z
    return batches

def size(v):return v.norm(dim=-1,keepdim=True).clamp(min=1e-10)
def maxrel(a,b):return float((size(a-b)/size(b)).max())
def advance(m,x,n,bs=1024):
    # H for any token as an isolated singleton. BaseLoop skips Q,K in the length-one path.
    shape=x.shape;y=x.reshape(-1,1,shape[-1])
    for i in range(n):
        y=t.cat([m.step(h,None,i) for h in y.split(bs)])
    return y.reshape(shape)
def hstart(m,x,first):
    out=x.clone();out[:,0]=first;return out
def variant(m,u,x,a,b,r,name):
    target=a[r];initial=x[:,0]
    if name=='hstart':return hstart(m,x,target)
    if name=='turn':return hstart(m,x,target*(size(initial)/size(target)))
    if name=='scale':return hstart(m,x,initial*(size(target)/size(initial)))
    if name=='blend':return hstart(m,x,.5*(target+initial))
    if name=='foreign':
        ids=t.where(u[:,0]==17,18,17)
        return hstart(m,x,advance(m,m.E[ids],r))
    if name=='bias':return hstart(m,x,initial+b[r]-b[0])
    if name=='mean':return hstart(m,x,b[r])
    if name=='second':
        out=x.clone();out[:,1]=advance(m,x[:,1],r);return out
    if name in ('all','rest'):
        out=advance(m,x,r)
        if name=='rest':out[:,0]=initial
        return out
    raise KeyError(name)
def run_core(m,x,k):
    for i in range(k):
        x=m.step(x,None,i)
    return x
def val_temp(m,h,u):
    # Calibrate inverse temperature by validation NLL. Only positions 4..126 enter the fit.
    v=h[:,4:-1].flatten(0,1);y=u[:,5:].flatten()
    grid=np.arange(10,33,dtype=np.int64)/20.
    loss=np.zeros(len(grid))
    for j in range(0,len(v),192):
        p=m.unembed(v[j:j+192]);w=y[j:j+192]
        yp=p.gather(1,w[:,None]).sum()
        for i,b in enumerate(grid):
            loss[i]+=float((b*p).logsumexp(1).sum()-b*yp)
    return float(grid[loss.argmin()]),dict(zip(map(str,grid),(loss/len(y)).tolist()))

def plan(phase,best):
    p={k:[] for k in K}
    for k in p:
        if phase=='validation':p[k]=list(PRESET)
        else:
            p[k]=list(dict.fromkeys(['native','hstart','temp',best[str(k)]]))
            if phase in ('test','news') and k==8:
                p[k]+=sorted(set(SECONDARY)-set(p[k]))
    return p

def panels(m,u,b,phase,best,temps,bs=8):
    schedule=plan(phase,best)
    diag=[];inputs={};fitted={}
    for ix,w in enumerate(u.split(bs)):
        x,_=m.enter(w);z=[x]
        for j in range(10):z.append(m.step(z[-1],None,j))
        a=[x[:,0]]
        for j in range(10):a.append(advance(m,a[-1],1))
        first=max(maxrel(a[j],z[j][:,0]) for j in range(11))
        packet={'10/native':m.exit(z[10])}
        for k,methods in schedule.items():
            r=10-k
            base=m.exit(z[k]);packet[f'{k}/native']=base
            if phase=='validation':
                assert len(w)==len(u)
                temps[str(k)],fitted[str(k)]=val_temp(m,base,w)
            for name in methods:
                if name=='native':continue
                if name=='temp':read=temps[str(k)]*base
                elif name=='contrast':read=1.5*base-.5*m.exit(z[1])
                else:
                    v=variant(m,w,x,a,b,r,name)
                    y=run_core(m,v,k);read=m.exit(y)
                    if name=='hstart':
                        assert t.equal(v[:,1:],x[:,1:])
                        diag.append(dict(window=ix*bs,k=k,first_cast=first,
                                         first_after=maxrel(y[:,0],z[10][:,0]),
                                         first_before=maxrel(v[:,0],z[r][:,0])))
                packet[f'{k}/{name}']=read
        for key,d in packet.items():inputs.setdefault(key,[]).append(d)
        print(phase,ix*bs+len(w),'hidden readouts',len(packet),'time',time.monotonic(),flush=True)
    h={key:t.cat(v) for key,v in inputs.items()}
    # panel.matrix reuses the reference distribution on each block of 128 positions.
    stats=matrix(m,h['10/native'],h,u,chunk=128)
    return stats,diag,fitted

def means(stats,key):
    rows=[]
    for name,q in stats.items():
        assert q.shape[1:]==(T-1,4) and np.isfinite(q).all()
        d,method=name.split('/')
        for start,end in ((4,T-1),(0,T-1),(4,47)):
            z=q[:,start:end].astype(float)
            a,b,c,g=z.mean((0,1))
            rows.append(dict(split=key,k=int(d),method=method,start=start,end=end,windows=len(q),positions=z.size//4,
                             agree=100*a,accuracy=100*b,nll=c,kl=g,nll0=z[0,:,2].mean()))
    return rows
def compare_pilot(m,dest,bs):
    # Previous independent pilot generated two random 48-token crops, without the per-record newline.
    key='validation';gen=np.random.default_rng(6259)
    import pyarrow.parquet as pq
    raw=pq.read_table(data(key),columns=['text'],use_threads=False).column(0).to_pylist();rows=[];names=[]
    for i in gen.permutation(len(raw)):
        ids=m.tok.encode(raw[i].strip(),add_special_tokens=False).ids
        if len(ids)<48:continue
        pos=int(gen.integers(len(ids)-47));names.append([int(i),pos]);rows.append(ids[pos:pos+48])
        if len(rows)==2:break
    u=t.tensor(rows,dtype=t.long,device=m.dev)
    x,_=m.enter(u)
    v=m.exit(run_core(m,x,10));stats=matrix(m,v,dict(native=v),u)
    value=float(stats['native'][:,4:,2].astype(float).mean())
    print('pilot replay',names,digest(rows),value,flush=True)
    return dict(pilot_windows=names,pilot_nll=value,pilot_sha=digest(rows))

@t.inference_mode()
def run(dest,threads=3,smoke=False):
    t.set_num_threads(threads);t.set_num_interop_threads(1);t.backends.cuda.matmul.allow_tf32=False
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    device='cpu'
    start=time.monotonic()
    env={k:md.version(k) for k in ('torch','numpy','pyarrow','safetensors','tokenizers','requests')}
    print('runtime',env,threads,flush=True)
    m=BaseLoop('2x10',device,check=True)
    assert (m.lead,m.core,m.L,m.tail)==(0,2,10,0)
    lex=np.random.default_rng(3305998).choice(128000,128,replace=False)
    mean=t.tensor(lex,device=m.dev)
    v=m.E[mean];b=[v.mean(0)]
    for j in range(3):v=advance(m,v,1);b.append(v.mean(0))
    manifest=dict(runtime=env,threads=threads,T=T,fields=REPORT,model=REVISIONS['2x10'],lex_sha=digest(lex),
                 tokenizer_sha=sha(get('llama','tokenizer.json')),config_sha=sha(get('2x10','config.json')),
                 plan={},input={},diag={},corpora={},start=4,end=T-1,**compare_pilot(m,dest,8))
    print('model',manifest['model'],flush=True)
    rows=[];best={};temps={}
    for key in ('validation','test','news'):
        n,b2=(6,0) if key=='validation' else (48,48)
        if smoke:n,b2=1,(1 if b2 else 0)
        batches=sample(m,key,n,b2)
        manifest['corpora'][key]=sha(data(key))
        for phase,batch in batches.items():
            ids=batch['ids'];u=t.as_tensor(ids,device=device)
            manifest['input'][phase]=dict(ids_sha=digest(ids),windows=len(u),**{k:v.tolist() for k,v in batch.items() if k!='ids'})
            manifest['plan'][phase]=plan(phase,best)
            print('input',phase,len(u),digest(ids),'elapsed',time.monotonic()-start,flush=True)
            stats,diag,fit=panels(m,u,b,phase,best,temps)
            manifest['diag'][phase]=diag
            np.savez_compressed(dest/(phase+'.npz'),**{k.replace('/','_'):v for k,v in stats.items()})
            q=means(stats,phase);rows.extend(q)
            if phase=='validation':
                manifest['grid']=fit
                for k in K:
                    choices={r['method']:r['nll'] for r in q if r['start']==4 and r['end']==T-1
                             and r['k']==k and r['method']!='hstart'}
                    best[str(k)]=min(choices,key=choices.get)
                manifest['best']=best;manifest['inverse_temp']=temps
                print('best validation controls',best,temps,flush=True)
            for row in q:
                if row['start']==4 and row['end']==T-1:
                    print(phase,row['k'],row['method'],round(row['nll'],6),round(row['kl'],6),round(row['nll0'],6),flush=True)
            write(rows,dest/'scores.csv')
            manifest.update(elapsed=time.monotonic()-start,rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('done',len(rows),'elapsed',time.monotonic()-start,flush=True)
