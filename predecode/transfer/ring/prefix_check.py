"""Numerical lemma checks on small random Llama blocks and the all-query oracle."""
import sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'native'))
import torch as t
import numpy as np
from stories import phases
from prefix import *

class Small(BaseLoop):
    def __init__(self,num):
        self.dev='cpu';self.dtype=t.float32;self.D=32;self.d=4
        self.lead=self.tail=0;self.tied=True;self.L=10;self.core=2
        self.cs,self.sn=phases(self.d,3000.,160,'cpu')
        self.E=t.randn(31,self.D)*.5
        self.head=t.randn(31,self.D)*.2
        self.w={'model.norm.weight':t.ones(self.D)}
        shapes={'self_attn.q_proj':(32,32),'self_attn.k_proj':(8,32),
                'self_attn.v_proj':(8,32),'self_attn.o_proj':(32,32),
                'mlp.up_proj':(56,32),'mlp.gate_proj':(56,32),'mlp.down_proj':(32,56)}
        for j in range(2):
            stem='model.layers.layers.'+str(j)+'.'
            for nm,shape in shapes.items():
                self.w[stem+nm+'.weight']=t.randn(*shape)*num/math.sqrt(shape[-1])
            for which in ('input_layernorm','post_attention_layernorm'):
                self.w[stem+which+'.weight']=t.ones(self.D)+.1*t.randn(self.D)
@t.inference_mode()
def suite():
    t.set_num_threads(1);t.set_num_interop_threads(1)
    for seed,scale in [(7223,.35),(1422,.55),(80132,.85)]:
        t.manual_seed(seed);m=Small(scale)
        u=t.randint(0,len(m.E),(3,128))
        h,diag=inspect(m,u,0,True)
        x,_=m.enter(u)
        keys=['reference','common','full_last','kv0','dynamic','last','cropped','singleton','standalone_last','anchor']
        for field in keys:
            v=max(row[field] for row in diag)
            print(seed,field,v)
            assert v<1.e-4
        assert min(row['kv0_self'] for row in diag)>1.e-3
        # Independently build shorter programs ending at each tested target.
        for k in K:
            for j in (0,1,3,7,13,31,37,59,80,94,105,126):
                prefix=raw_steps(m,x[:,:j],10-k) if j else x[:,:0]
                out=raw_steps(m,t.cat([prefix,x[:,j:j+1]],dim=1),k)
                y=m.exit(out[:,j])
                assert maxrel(y,h[f'{k}_late'][:,j])<1.e-4
                # Causal check. No later input may affect the current query.
        q=u.clone();q[:,65:]=(q[:,65:]+2)%len(m.E)
        h2,_=inspect(m,q,0,False)
        for key in h:
            assert maxrel(h[key][:,:65],h2[key][:,:65])<1.e-5
        if seed==7223:
            scores,checks=panel(m,u,bs=2)
            rows=aggregate(scores,'check')
            assert len(scores)==28 and len(rows)==140
            assert np.all(scores['10_teacher'][:,:,3]==0)
            for k in K:
                for p in PS:
                    assert np.max(np.abs(scores[f'{k}_p{p}'][:,:p,3]))<1.e-5
        print('passed',seed,flush=True)
if __name__=='__main__':suite()
