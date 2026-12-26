"""Incremental inference for the IFM Ouro loop. Reuse an advanced first state with no change to any weight."""
from pathlib import Path
import math,sys,time,json,gc
import torch as t
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
from runs import ifmthree as core
t.set_num_threads(1)
def move(m,dev,length=2048):
    assert not len(m.p) and not len(m.c) and m.L==4 and len(m.r)==28
    m.dev=dev
    m.blocks=[tuple(a.to(dev) for a in b) for b in m.blocks]
    for attr in ('embedding','final_weight','output'):setattr(m,attr,getattr(m,attr).to(dev))
    freq=t.tensor([m.base**(i/m.d) for i in range(0,m.d,2)],dtype=m.embedding.dtype).reciprocal()
    angles=t.outer(t.arange(length,dtype=freq.dtype),freq)
    rot=t.polar(t.ones_like(angles),angles)[:,None]
    assert t.allclose(rot[:len(m.rot)],m.rot.cpu())
    m.rot=rot.to(dev)
    return m
def advance(m,u,r):
    h=m.enter(u[:,:1])
    for j in range(r):h=m.step(h)
    return h
def direct(m,u,depth,lead):
    x=m.enter(u)
    if lead:x=t.cat([advance(m,u,lead),x[:,1:]],1)
    for k in range(depth):x=m.step(x)
    return m.read(x)
class Cached:
    def __init__(self,m,depth=3,lead=2):
        self.m=m;self.depth=depth;self.lead=lead
        assert depth>0 and lead>=0
    def allocate(self,batch,length):
        m=self.m;assert 1<=length<=len(m.rot)
        self.kv=t.empty(self.depth,len(m.r),2,batch,m.G,length,m.d,dtype=m.embedding.dtype,device=m.dev)
        self.pos=0
    @property
    def kv_bytes(self):return self.kv.numel()*self.kv.element_size()
    @t.inference_mode()
    def consume(self,u,initial=None):
        m=self.m;B,L=u.shape;start=self.pos;stop=start+L
        assert B==self.kv.shape[3] and L>0 and stop<=self.kv.shape[-2]
        x=m.embedding[u]
        if start==0 and self.lead:
            first=advance(m,u,self.lead) if initial is None else initial
            assert first.shape==(B,1,m.D)
            x=t.cat((first,x[:,1:]),1)
        elif initial is not None:raise ValueError('initial state applies to the first token only')
        def rotate(y):
            # Real arithmetic here and complex in the reference implementation.
            a,b=y[...,0::2],y[...,1::2]
            return t.stack((a*c-b*s,b*c+a*s),dim=-1).flatten(-2)
        c=m.rot[start:stop].real;s=m.rot[start:stop].imag
        mask=None
        if start and L>1:mask=t.arange(stop,device=m.dev)[None,:]<=t.arange(start,stop,device=m.dev)[:,None]
        for k in range(self.depth):
            for j,(norm,w,wo,n2,f,f2) in enumerate(m.blocks):
                q,key,value=F.linear(core.rms(x,norm,m.eps),w).split((m.D,m.G*m.d,m.G*m.d),dim=-1)
                q=rotate(q.view(B,L,m.H,m.d)).transpose(1,2)
                key=rotate(key.view(B,L,m.G,m.d)).transpose(1,2)
                value=value.view(B,L,m.G,m.d).transpose(1,2)
                a,b=self.kv[k,j].unbind(0)
                a[:,:,start:stop].copy_(key);b[:,:,start:stop].copy_(value)
                if start:key=a[:,:,:stop];value=b[:,:,:stop]
                repeat=m.H//m.G
                v=F.scaled_dot_product_attention(q,key.repeat_interleave(repeat,1),value.repeat_interleave(repeat,1),
                     attn_mask=mask,is_causal=(start==0 and L>1))
                x=x+F.linear(v.transpose(1,2).reshape(B,L,m.D),wo)
                g,h=F.linear(core.rms(x,n2,m.eps),f).chunk(2,-1)
                x=x+F.linear(F.silu(g)*h,f2)
        self.pos=stop
        return m.read(x)
    def next(self,u,initial=None):
        y=self.consume(u,initial)
        return self.m.logits(y[:,-1]).argmax(-1,keepdim=True)

def sync(m):
    if str(m.dev).startswith('cuda'):t.cuda.synchronize(m.dev)
@t.inference_mode()
def check(m,real=False):
    rng=np.random.default_rng(411718)
    L=13 if real else 14
    u=t.tensor(rng.integers(0,m.V,(2,L)),device=m.dev)
    data=[]
    for depth,lead in [(4,0),(3,0),(3,2),(4,2)]+([] if real else [(1,3),(2,1),(3,3)]):
        ref=direct(m,u,depth,lead);truth=m.logits(ref)
        chunks=((L,),(1,5,L-7,1),(7,L-7))
        if not real:chunks+=((1,)*L,)
        stream=Cached(m,depth,lead)
        for parts in chunks:
            stream.allocate(len(u),L)
            first=advance(m,u,lead) if lead and len(parts)==2 else None
            joined=t.cat([stream.consume(part,first if j==0 else None) for j,part in enumerate(u.split(parts,dim=1))],1)
            assert joined.shape==ref.shape
            scores=m.logits(joined)
            discrepancy=int((scores.argmax(2)!=truth.argmax(2)).sum())
            error=float(((scores-truth).norm(dim=-1)/truth.norm(dim=-1)).max())
            assert error<3.e-4 and not discrepancy,(error,discrepancy)
            data.append(dict(lead=lead,depth=depth,read=list(parts),rows=len(u)*L,rel=error,changed=discrepancy,bytes=stream.kv_bytes))
    print('cache verification',len(data),'comparisons',sum(r['rows'] for r in data),'max rel',max(r['rel'] for r in data),flush=True)
    return data
@t.inference_mode()
def bench(m,dest,quick=False):
    rng=np.random.default_rng(541702)
    modes={'full':(4,0),'raw':(3,0),'lead':(3,2),'cached':(3,2)}
    rows=[]
    def clock():sync(m);return time.perf_counter()
    for b,T in ([(1,10),(3,8)] if quick else [(1,64),(1,512),(8,128),(8,512)]):
        extra=2 if quick else 16
        u=t.as_tensor(rng.integers(0,m.V,(b,T)),device=m.dev)
        h=advance(m,u,2)
        for r in range(-1 if quick else -2,2 if quick else 9):
            outputs={}
            for position,k in enumerate(rng.permutation(list(modes))):
                p,q=modes[k];model=Cached(m,p,q)
                sync(m)
                if str(m.dev).startswith('cuda'):t.cuda.reset_peak_memory_stats(m.dev)
                begin=clock()
                model.allocate(b,T+extra)
                y=model.next(u,h if k=='cached' else None);mid=clock()
                ys=[y]
                for _ in range(extra):
                    y=model.next(y);ys.append(y)
                stop=clock()
                if str(m.dev).startswith('cuda'):peak=t.cuda.max_memory_allocated(m.dev)
                else:peak=0
                outputs[k]=t.cat(ys,1).cpu().numpy()
                if r>=0:rows.append(dict(batch=b,prefix=T,extra=extra,repeat=r,order=position,mode=k,kv=model.kv_bytes,
                    allocated_peak=peak,first=mid-begin,continuation=stop-mid,total=stop-begin))
                del model
            assert np.array_equal(outputs['lead'],outputs['cached'])
        print('timed',b,T,len(rows),flush=True)
        core.rows_csv(Path(dest)/'ouro-time.csv',rows)
if __name__=='__main__':
    m,_=core.tiny('ouro',t.float32)
    folder=Path('cache/bn');folder.mkdir(exist_ok=True,parents=True)
    move(m,'cpu');check(m);bench(m,folder,True)
