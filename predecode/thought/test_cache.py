"""Independent attention implementation and cache tests. No remote code."""
from pathlib import Path
import math,sys,time
import torch as t
from torch.nn import functional as F
from thought.ouro import Weights,Store,reflect,Decode
def naive(m,ids):
    # unfused cache-free CPU reference, attention with explicit softmax
    def N(x,w):
        return (x.float()*(x.float().square().mean(-1,True)+1.e-6).rsqrt()).to(x.dtype)*w
    B,T=ids.shape
    x=m.E[ids]
    angle=t.arange(T)[:,None].float()*(10**(-6*t.arange(0,m.D,2).float()/m.D))
    phi=t.complex(angle.cos(),angle.sin())
    def rope(a):
        u,v=a.float().chunk(2,-1)
        w=phi*t.complex(u,v)
        return t.cat([w.real,w.imag],-1).to(a.dtype)
    for k in range(m.R):
        for qkv,o,gu,d,ni,no,nf,nz in m.layers:
            qs=qkv.chunk(3) if m.fuse else qkv
            gs=gu.chunk(2) if m.fuse else gu
            q,key,val=[(N(x,ni)@w.T).reshape(B,T,m.H,m.D).transpose(1,2) for w in qs]
            w=(rope(q).float()@rope(key).float().transpose(-1,-2)) / math.sqrt(m.D)
            w=w.masked_fill(t.ones(T,T).triu(diagonal=1).bool(),-t.inf).softmax(-1)
            y=(w@val.float()).to(x.dtype).transpose(1,2).reshape(B,T,m.W)
            x=x+N(y@o.T,no)
            z=N(x,nf)
            x=x+N((F.silu(z@gs[0].T)*(z@gs[1].T))@d.T,nz)
        x=N(x,m.N)
    return x
@t.inference_mode()
def run():
    t.manual_seed(491)
    for fused in [False,True]:
        m=Weights(fuse=fused);s=Store(m,3,26)
        src=t.randint(8,m.V,(3,15));src[:,0]=1
        ref=naive(m,src)
        base=s.read(src)
        t.testing.assert_close(base,ref,atol=2.e-5,rtol=2.e-5)
        lengths0=[7,8,11]
        rows=[r[:k].tolist() for r,k in zip(src,lengths0)]
        a,_=s.process(rows)
        suf=t.stack([r[k:k+3] for r,k in zip(src,lengths0)])
        h=s.read(suf,a)
        gold=t.stack([r[k:k+3] for r,k in zip(ref,lengths0)])
        t.testing.assert_close(h,gold,atol=2.e-5,rtol=2.e-5)
        check=s.kv.clone()
        probes={}
        for mode,slot in [('same',0),('shift',0),('shift',1),('mirror',0),('k',0),('v',0)]:
            v,prev=s.probe_slot(mode,slot)
            if mode=='mirror':
                t.testing.assert_close(v[:-1].norm(dim=-1),prev[1:].norm(dim=-1))
                t.testing.assert_close((v[:-1]-prev[:-1]).norm(dim=-1),(prev[1:]-prev[:-1]).norm(dim=-1))
            test=s.read(suf,a)
            if mode=='same':assert t.equal(h,test)
            else:assert not t.equal(h,test)
            probes[(mode,slot)]=test
            v.copy_(prev)
            for i,k in enumerate(lengths0):assert t.equal(check[:,:,:,i,:,:k],s.kv[:,:,:,i,:,:k])
        f=Decode(s,False)
        nxt=f(suf[:,0],a)
        assert t.equal(nxt,m.logits(gold[:,0]).argmax(-1))
        for i,k in enumerate(lengths0):s.kv[:,:,:,i,:,k:]=42.
        assert t.equal(s.read(suf,a),h)
        print('cache / reference / interventions / no leak',fused,float((gold-h).abs().max()))

    if len(sys.argv)>1:
        then=time.monotonic()
        m=Weights(Path(sys.argv[1]),dtype=t.bfloat16)
        u=t.tensor([[1,9690,198,2683,359,253,5356,11173,30,2,198,1,4093,198]])
        ref=naive(m,u)
        s=Store(m,1,32)
        h=s.read(u)
        a,b=m.logits(ref),m.logits(h)
        cut=s.read(u[:,:10])
        tail=s.read(u[:,10:],t.tensor([10]))
        c=m.logits(tail)
        k=lambda u,v:float((u.softmax(-1)*(u.log_softmax(-1)-v.log_softmax(-1))).sum(-1).mean())
        print('CPU BF16 reference',a.shape,k(a,b),int((a.argmax(-1)==b.argmax(-1)).sum()),k(b[:,10:],c),int((b[:,10:].argmax(-1)==c.argmax(-1)).sum()),round(time.monotonic()-then,2))
        assert k(a,b)<.06 and k(b[:,10:],c)<.05
if __name__=='__main__':run()
