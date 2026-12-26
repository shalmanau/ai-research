"""Check incremental causal evaluation against an independent unrolled implementation."""
from infer import *
from rates import propagate
from llama import Llama,phases
def tiny():
    m=Llama.__new__(Llama);m.D=64;m.d=8;m.w={};m.dev='cpu';m.dtype=t.float32
    m.E=t.randn(103,m.D)*.02;m.head=t.randn(103,m.D)*.08
    m.cs,m.sn=phases(m.d,10000.,256,'cpu')
    m.w['model.norm.weight']=t.ones(64)
    for i in range(2):
        s='model.layers.layers.'+str(i)+'.'
        for norm in ('input_layernorm','post_attention_layernorm'):m.w[s+norm+'.weight']=.9+.2*t.rand(64)
        for name,(u,v) in {'self_attn.q':(64,64),'self_attn.k':(16,64),'self_attn.v':(16,64),
                 'self_attn.o':(64,64),'mlp.gate':(160,64),'mlp.up':(160,64),'mlp.down':(64,160)}.items():
            m.w[s+name+'_proj.weight']=t.randn(u,v)*.017
    return m
def candidates(m,table):
    return {'native':Runtime(m),'early':Runtime(m,k=len(table)),'radius':Runtime(m,k=len(table),cue='radius'),
            'lead':Runtime(m,k=len(table),cue='lead'),'schedule':Runtime(m,table)}
@t.inference_mode()
def verify(m,ids,table,light=False):
    z,_=m.trajectory(ids)
    K=len(table);v=z[3]*((K-3)/(m.L-3))
    for j in range(3,K):v=m.step(v,None,j)
    a=z[0][:,:1]
    for j in range(m.L-K):a=m.step(a,None,j)
    h=t.cat([a,z[0][:,1:]],1)
    for j in range(K):h=m.step(h,None,j)
    out={'native':z[-1],'early':z[K],'radius':v,'lead':h,'schedule':propagate(m,z[0],t.as_tensor(table,device=m.dev))}
    for name,q in candidates(m,table).items():
        target=m.exit(out[name])
        q.allocate(*ids.shape)
        parts=[[ids.shape[1]],[3,4,ids.shape[1]-7]]
        if not light:parts+=[[1]*ids.shape[1],[ids.shape[1]-1,1],[1,ids.shape[1]-1]]
        for cut in parts:
            q.rewind()
            seq=t.cat([q.consume(x) for x in ids.split(cut,dim=1)],1)
            delta=float((seq-target).norm()/target.norm())
            err=float((seq-target).abs().max())
            top1=int((m.unembed(seq).argmax(-1)!=m.unembed(target).argmax(-1)).sum())
            print(name,len(cut),delta,err,top1,q.cache_bytes(),flush=True)
            assert q.p==ids.shape[1] and delta<5.e-4
        if not light:
            got=q.generate(ids[:,:4],5)
            prompt=ids[:,:4]
            for j in range(5):
                q.rewind();pred=q.step(prompt)
                assert t.equal(got[:,j:j+1],pred)
                prompt=t.cat([prompt,pred],1)
if __name__=='__main__':
    t.set_num_threads(1);t.manual_seed(821)
    verify(tiny(),t.randint(103,(3,19)),np.random.default_rng(95).uniform(.55,1.8,(8,4,2)).astype('f'))
    print('passed')
