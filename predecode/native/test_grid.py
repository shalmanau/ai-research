"""Small implementation checks that need no weights, labels or remote access."""
import sys
import tempfile
from pathlib import Path
import torch as t
import torch.nn.functional as F
import numpy as np
from types import SimpleNamespace
import timegrid,vgrid,policies,dilation,assess
class Fake:
    tag='test';L=10;D=80;dev='cpu';dtype=t.float32
    def __init__(self):
        g=t.Generator().manual_seed(5197)
        self.E=t.randn(46,self.D,generator=g)
        self.W=t.randn(self.D,self.D,generator=g)*.3
    def enter(self,u):return self.E[u],self.E[u]
    def step(self,h,a,i):return h+.2*t.tanh(F.normalize(h,dim=-1)@self.W)
    def exit(self,h):return F.normalize(h,dim=-1)
    def unembed(self,h):return h@self.E.T
    def trajectory(self,u,K=None):
        h,p=self.enter(u);z=[h]
        for j in range(K or self.L):z.append(self.step(z[-1],None,j))
        return z,p
def small(m,split,n,T,**kw):
    return t.randint(0,len(m.E),(n,min(T,16)),generator=t.Generator().manual_seed(dict(validation=2,train=4,noise=5)[split]))
@t.inference_mode()
def run():
    t.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)
        m=Fake()
        for module,cmd in [(timegrid,'dev'),(vgrid,'dev_v'),(dilation,'dev_dilate')]:
            module.ids=small
            table=getattr(module,cmd)(dest/cmd,m=m)
            assert all(np.isfinite(row['nll']) and row['positions']==66 for row in table)
            print('test ok',cmd,len(table),flush=True)
        for k in (5,6,7,8,9):
            old=policies.boosted;alter=policies.tr.advance
            policies.boosted=lambda m,z,*a:z[0]
            policies.tr.advance=lambda m,x,*a:x
            opts=[(op,a,b) for _,op,a,b in policies.radiation(m,[t.empty(1)],None,k)]
            assert len(opts)==len(set(opts))
            policies.boosted=old;policies.tr.advance=alter
        print('test ok policies',flush=True)
        rows=[assess.Entry(i,str(i),0,0,list(range(11+j)),8+j,3,0) for i,j in enumerate([1,4,0,9])]
        methods,v,tokens=assess.measure_batch(m,rows)
        assert v.shape==(4,11,5)
        for j,row in enumerate(rows):
            alt,a,b=assess.measure_batch(m,[row])
            assert alt==methods and np.allclose(v[j],a[0],rtol=.0002,atol=.0002)
        print('test ok assess',flush=True)
if __name__=='__main__':run()
