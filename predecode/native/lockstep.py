"""Controlled counterfactuals of direct first-slot messages. Never substitute a teacher query."""
from localtime import *
from dataclasses import dataclass
import itertools
@dataclass(frozen=True)
class Arm:
    fk:int=0
    fv:int=0
    rk:int=0
    rv:int=0
    delay:int=0
    beta:float=0.
    def indices(self,i):
        return i+self.fk,i+self.fv,i+(self.rk if i>=self.delay else 0),i+(self.rv if i>=self.delay else 0)
    @property
    def name(self):
        return f'F{self.fk}{self.fv}R{self.rk}{self.rv}D{self.delay}B{self.beta:g}'

def family(compact=False):
    for f,r in itertools.product([0,2],repeat=2):yield Arm(f,f,r,r)
    if compact:return
    for f in (0,2):
        for k,v in [(0,2),(2,0)]:
            yield Arm(k,v,f,f)
            yield Arm(f,f,k,v)
        for beta in (-3,3):yield Arm(0,0,f,f,beta=beta)
        for delay in (1,2,3):yield Arm(f,f,2,2,delay)
    for f,r in [(1,0),(1,2),(0,1),(2,1),(1,1)]:yield Arm(f,f,r,r)

def expand132(m,raw):
    u=t.as_tensor(raw,device=m.dev)
    assert u.shape==(132,) and u.dtype==t.float32
    x=t.zeros((12,128),device=m.dev)
    x[4:8]=u[-4:,None]*u[None,:128]
    return m.linear(x.reshape(1,-1),'model.layers.layers.0.self_attn.o_proj').reshape(1,1,-1).float()

def get_buffer(m,u):
    v=LocalTime(m,basepos=0)
    goal=v.consume(u,m.L)
    assert len(v.history)==1 and v.history[0].depth==10
    return goal,v.history[0].cells
def past(cache,slot,i,j):
    a,b,c,d=slot.indices(i)
    k=t.cat([cache[a][j][0][:,:,:1],cache[c][j][0][:,:,1:]],2)
    v=t.cat([cache[b][j][1][:,:,:1],cache[d][j][1][:,:,1:]],2)
    return k,v
def one_attention(q,k,v,ks,vs,start,simple=False):
    B,H,N,T=q.shape;G=k.shape[1];r=H//G
    # In the independent check, run every query with exactly its visible prefix and its own diagonal.
    if simple:
        parts=[]
        for i in range(N):
            a=t.cat([ks[:,:,:start+i],k[:,:,i:i+1]],2).repeat_interleave(r,1)
            b=t.cat([vs[:,:,:start+i],v[:,:,i:i+1]],2).repeat_interleave(r,1)
            score=(q[:,:,i:i+1]@a.transpose(-1,-2))*(T**-.5)
            parts.append(score.softmax(-1)@b)
        return t.cat(parts,2)
    # Merge the live diagonal into an otherwise frozen history.
    assert ks.shape[2]==vs.shape[2]==N+start
    def spread(z):return z.repeat_interleave(r,1)
    Q=q
    score=Q@spread(ks).transpose(-1,-2)
    rows=t.arange(N,device=q.device)
    diag=rows+start
    score[:,:,rows,diag]=(Q*spread(k)).sum(-1)
    keep=t.arange(N+start,device=q.device)[None,:]<=diag[:,None]
    p=(score*(T**-.5)).masked_fill_(~keep,-t.inf).softmax(-1)
    direct=p[:,:,rows,diag].unsqueeze(-1)
    p=p.masked_fill(t.arange(N+start,device=q.device)[None,:]==diag[:,None],0)
    return p@spread(vs)+direct*spread(v)

def replay(m,u,cache,arms,start=1,bias=None,simple=False):
    # Evaluate only the N rows requested. All other runs are read-only.
    bs=len(u);nt=len(arms)
    assert start>=1 and u.shape[1]>start and len(cache)==m.L
    v=m.E[u[:,start:]].float().repeat(nt,1,1)
    if any(a.beta for a in arms):
        assert bias is not None
        add=bias*t.as_tensor([a.beta for a in arms],device=m.dev,dtype=t.float32).repeat_interleave(bs)[:,None,None]
    else:add=None
    for i in range(8):
        for j in range(m.core):
            q,k,w=qkv(m,v,j,start)
            kt,vt=[t.cat(block,0) for block in zip(*(past(cache,arm,i,j) for arm in arms))]
            heads=one_attention(q,k,w,kt,vt,start,simple)
            z=v+(add if j==0 and 3<=i<=5 and add is not None else 0)
            v=complete(m,z,j,heads)
    return v.reshape(nt,bs,u.shape[1]-start,-1)
def live_first(m,u):
    z=m.E[u].float()
    x=z[:,:1]
    for i in range(2):x=m.step(x,None,i)
    h=t.cat([x,z[:,1:]],1)
    for i in range(8):h=m.step(h,None,i)
    return h
def padding(tensor,dim=1):
    return t.cat([tensor,tensor.narrow(dim,tensor.size(dim)-1,1)*0],dim)
