"""Static and query-specific prefix promotion in a shared causal Llama block."""
from pathlib import Path
import math,sys,json,time,resource,importlib.metadata as md
import numpy as np
import torch as t
import torch.nn.functional as F
from stories import att
from family import BaseLoop,REVISIONS
from panel import matrix
from texts import data
from source import sha,get
from hstart import advance,sample,digest,write,REPORT,K,T
PS=(1,2,4,8,16,32)
PERIODS=((32,127),(32,64),(64,96),(96,127),(126,127))
def maxrel(a,b):
    return float(((a-b).norm(dim=-1)/b.norm(dim=-1).clamp(min=1e-10)).max())

def pack_attention(m,q,k,v,teacher,role):
    """For query i, use teacher j<i and only the active diagonal. Keep each position's rotation."""
    B,N=q.shape[:2];d=m.d
    c,s=m.cs[:N].to(q.dtype),m.sn[:N].to(q.dtype)
    def split(y):return y.view(B,N,-1,d).transpose(1,2)
    def rotary(y):
        a,b=split(y).chunk(2,-1)
        return t.cat([a*c-b*s,b*c+a*s],-1)
    kt,vt=teacher
    if role=='rest':
        kt=t.cat([k[:,:1],kt[:,1:]],1);vt=t.cat([v[:,:1],vt[:,1:]],1)
    else:assert role=='late'
    Q=rotary(q);A=t.cat([rotary(kt),rotary(k)],2);V=t.cat([split(vt),split(v)],2)
    count=Q.shape[1]//A.shape[1];assert Q.shape[1]==count*A.shape[1]
    if count!=1:A=A.repeat_interleave(count,1);V=V.repeat_interleave(count,1)
    i=t.arange(N,device=q.device)
    allowed=t.cat([i[:,None]>i,i[:,None]==i],1)
    z=F.scaled_dot_product_attention(Q,A,V,attn_mask=allowed)
    return z.transpose(1,2).reshape(B,N,-1)
def block(m,h,cache=None,sources=None,role='native'):
    for j in range(m.core):
        stem=f'model.layers.layers.{j}.'
        y=m.norm(h,stem+'input_layernorm')
        q,k,v=[m.linear(y,stem+'self_attn.'+c+'_proj') for c in 'qkv']
        if cache is not None:cache.append((k,v))
        if role in ('late','rest'):
            b=pack_attention(m,q,k,v,sources[j],role)
        else:
            if role=='first':
                kt,vt=sources[j]
                k=t.cat([kt[:,:1],k[:,1:]],1);v=t.cat([vt[:,:1],v[:,1:]],1)
            else:assert role=='native'
            b=att(q,k,v,m.cs,m.sn,m.d)
        h=h+m.linear(b,stem+'self_attn.o_proj').float()
        y=m.norm(h,stem+'post_attention_layernorm')
        f=F.silu(m.linear(y,stem+'mlp.gate_proj'))*m.linear(y,stem+'mlp.up_proj')
        h=h+m.linear(f,stem+'mlp.down_proj').float()
    return h

def raw_steps(m,x,n):
    for i in range(n):x=m.step(x,None,i)
    return x
def fixed(m,x,z,p,k):
    y=t.cat([z[10-k][:,:p],x[:,p:]],1)
    return raw_steps(m,y,k)
def replay(m,x,full,k,role):
    for message in full[10-k:]:
        x=block(m,x,sources=message,role=role)
    return x

def inspect(m,u,first,deep=False):
    x,_=m.enter(u);z=[x];full=[]
    for j in range(10):
        full.append([]);z.append(block(m,z[-1],cache=full[-1]))
    check=raw_steps(m,x,10) if deep else z[10]
    diagnostics=[]
    views={'10_teacher':m.exit(z[10])}
    for k in K:
        r=10-k
        suffix=f'{k}_'
        aliases={f'p{p}':fixed(m,x,z,p,k) for p in PS}
        aliases.update(p0=z[k],late=replay(m,x,full,k,'late'),rest=replay(m,x,full,k,'rest'))
        patch=replay(m,x,full,k,'first')
        # The query at t=N-2 predicts the final token. The final row never enters a score.
        j=u.shape[1]-2
        full_last=fixed(m,x,z,j,k)
        diag=dict(k=k,start=first,n=len(u),reference=maxrel(check,z[10]),
                  kv0=maxrel(patch[:,1:],aliases['p1'][:,1:]),
                  kv0_self=maxrel(patch[:,0],aliases['p1'][:,0]),
                  common=max(maxrel(aliases[f'p{p}'][:,:p],z[10][:,:p]) for p in PS),
                  dynamic=max(maxrel(aliases[f'p{p}'][:,p],aliases['late'][:,p]) for p in PS),
                  last=maxrel(full_last[:,j],aliases['late'][:,j]),
                  full_last=maxrel(full_last[:,:j],z[10][:,:j]),
                  anchor=maxrel(aliases['rest'][:,0],z[k][:,0]))
        if deep:
            # Independent path: only p visible during the first r steps, separately per prefix length.
            diag['cropped']=max(maxrel(raw_steps(m,x[:,:p],r),z[r][:,:p]) for p in PS)
            a=t.cat([advance(m,x[:,0],r)[:,None],x[:,1:]],1)
            diag['singleton']=maxrel(raw_steps(m,a,k),aliases['p1'])
            a=t.cat([raw_steps(m,x[:,:j],r),x[:,j:j+1]],dim=1)
            diag['standalone_last']=maxrel(raw_steps(m,a,k)[:,j],aliases['late'][:,j])
        assert all(math.isfinite(v) for v in diag.values())
        diagnostics.append(diag)
        for key,y in aliases.items():
            views[suffix+key]=m.exit(y)
    return views,diagnostics
def panel(m,u,bs=8):
    stats={};diag=[]
    for step,v in enumerate(u.split(bs)):
        h,checks=inspect(m,v,step*bs,step==0)
        diag+=checks
        q=matrix(m,h['10_teacher'],h,v,chunk=128)
        for key,a in q.items():stats.setdefault(key,[]).append(a)
        print('batch',step*bs,'max errors',*(f'{fld} {max(d[fld] for d in checks):.4g}' for fld in ('common','kv0','dynamic','last')),flush=True)
    return {name:np.concatenate(seq,axis=0) for name,seq in stats.items()},diag
def aggregate(stats,phase):
    rows=[]
    for name,q in stats.items():
        assert q.shape[1:]==(T-1,4) and np.isfinite(q).all()
        depth,method=name.split('_')
        for start,end in PERIODS:
            a,b,c,g=q[:,start:end].astype(float).mean((0,1))
            rows.append(dict(split=phase,k=int(depth),method=method,start=start,end=end,windows=len(q),positions=len(q)*(end-start),
                             agree=100*a,accuracy=100*b,nll=c,kl=g))
    return rows

@t.inference_mode()
def run(dest,threads=3):
    t.set_num_threads(threads);t.set_num_interop_threads(1);t.backends.cuda.matmul.allow_tf32=False
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    env={k:md.version(k) for k in ('torch','numpy','pyarrow','safetensors','tokenizers','requests')}
    print('runtime',env,threads,flush=True)
    m=BaseLoop('2x10','cpu',check=True)
    assert (m.lead,m.core,m.L,m.tail)==(0,2,10,0)
    manifest=dict(runtime=env,threads=threads,T=T,fields=REPORT,model=REVISIONS['2x10'],
                 tokenizer_sha=sha(get('llama','tokenizer.json')),config_sha=sha(get('2x10','config.json')),
                 input={},diag={},corpora={},start=32,end=T-1,p=PS)
    rows=[]
    for key in ('validation','test','news'):
        phase=key if key=='validation' else key+'_extra'
        batch=sample(m,key,6,0)['validation'] if key=='validation' else sample(m,key,48,48)[phase]
        manifest['corpora'][key]=sha(data(key))
        ids=batch['ids'];u=t.as_tensor(ids,device=m.dev)
        manifest['input'][phase]=dict(ids_sha=digest(ids),windows=len(u),**{k:v.tolist() for k,v in batch.items() if k!='ids'})
        print('input',phase,len(u),digest(ids),'elapsed',time.monotonic()-start,flush=True)
        stats,diag=panel(m,u)
        manifest['diag'][phase]=diag
        np.savez_compressed(dest/(phase+'.npz'),**stats)
        q=aggregate(stats,phase);rows.extend(q)
        for row in q:
            if row['start']==32 and row['end']==T-1:
                print(phase,row['k'],row['method'],round(row['nll'],6),round(row['kl'],6),flush=True)
        write(rows,dest/'scores.csv')
        manifest.update(elapsed=time.monotonic()-start,rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('done',len(rows),'elapsed',time.monotonic()-start,flush=True)
