"""Local read-only weights and single-position dynamics. No language readout in the search model."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
from dataclasses import dataclass,asdict
import time,math,hashlib,sys,json,csv
import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
t.set_num_threads(1)
BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'transfer/results/ring/impulse'
MODELS={
'muon': ('LoopLM-Llama3Arch-2x10-Muon','17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0',10,8,2,128000),
'lee': ('ldepth-looped-2x8-1e18-d896','a7e31984bb9d99a804366996b24db11a29c0656b4c63e295f147ecd2feaa6fa8',8,6,2,50256),
'lee4': ('ldepth-looped-4x4-1e18-d896','49aa1562331eeefe104c6af52d364e39a9f52715f3470151543b365f696d9a12',4,3,4,50256)}
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(rows,p):
    with p.open('w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def dump(z,p):p.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
def bf(x):return float(t.tensor(x,dtype=t.bfloat16))

@dataclass(frozen=True)
class Edit:
    j:int
    row:int
    col:int
    before:float
    after:float
    @property
    def delta(self):return self.after-self.before

class Core:
    def __init__(self,tag):
        self.tag=tag
        name,pin,self.L,self.k,self.J,self.vmax=MODELS[tag]
        self.r=self.L-self.k;self.a=math.ceil(self.L/4)
        self.root=BASE/'cache/native'/name
        self.path=self.root/'model.safetensors'
        assert self.path.is_file() and sha(self.path)==pin
        self.pin=pin
        self.muon=(tag=='muon')
        self.eps=1.e-5
        self.d=128 if self.muon else 64
        self.rep=4 if self.muon else 1
        self.prefix='model.layers.layers.' if self.muon else 'model.stack.layers.'
        self.ff='mlp.up_proj' if self.muon else 'ffn.w3'
        self.blocks=[]
        with safe_open(self.path,framework='pt',device='cpu') as f:
            self.E=f.get_tensor('model.embed_tokens.weight' if self.muon else 'model.token_embeddings.weight')
            self.D=self.E.shape[1]
            for j in range(self.J):
                prefix=self.prefix+str(j)+'.'
                def mat(key):return f.get_tensor(prefix+key+'.weight').float()
                if self.muon:
                    block=dict(pre=mat('input_layernorm'),post=mat('post_attention_layernorm'),
                               v=mat('self_attn.v_proj'),o=mat('self_attn.o_proj'),
                               gate=mat('mlp.gate_proj'),up=mat('mlp.up_proj'),down=mat('mlp.down_proj'))
                else:
                    block=dict(pre=None,post=None,v=mat('attn.v_proj'),o=mat('attn.output_proj'),
                               gate=mat('ffn.w1'),up=mat('ffn.w3'),down=mat('ffn.w2'))
                # Preserve the source memory map and ensure a private tensor for one-coordinate edits.
                block['up']=block['up'].clone()
                assert block['up'].shape==block['gate'].shape==block['down'].T.shape
                assert block['v'].shape[0]*self.rep==self.D
                self.blocks.append(block)
    def enter(self,ids):return self.E[t.as_tensor(ids,dtype=t.long)].float()
    def norm(self,x,w):return F.rms_norm(x,(self.D,),w,self.eps)
    def single(self,h,n,trace=False,edits=None):
        """[batch,width] without edits, [edits,batch,width] with coordinate updates."""
        idx={}
        if edits is not None:
            h=h[None].expand(len(edits),*h.shape)
            for j in range(self.J):
                active=[(i,e) for i,e in enumerate(edits) if e.j==j]
                if not active:continue
                idx[j]=(t.tensor([i for i,e in active]),
                        t.tensor([e.row for i,e in active]),t.tensor([e.col for i,e in active]),
                        t.tensor([e.delta for i,e in active],dtype=t.float32))
        tape={key:[] for key in ('x','gate','up','h')}
        states=[h];vs=[]
        for i in range(n):
            values=[]
            for j,b in enumerate(self.blocks):
                v=F.linear(self.norm(h,b['pre']),b['v']);values.append(v)
                z=v if self.rep==1 else v.unflatten(-1,(-1,self.d)).repeat_interleave(self.rep,-2).flatten(-2)
                h=h+F.linear(z,b['o'])
                x=self.norm(h,b['post']);g=F.silu(F.linear(x,b['gate']));u=F.linear(x,b['up'])
                if trace:
                    for key,vv in (('x',x),('gate',g),('up',u),('h',h)):tape[key].append(vv)
                if j in idx:
                    ii,row,col,delta=idx[j]
                    u[ii,:,row]+=x[ii,:,col]*delta[:,None]
                h=h+F.linear(g*u,b['down'])
            vs.append(t.cat(values,-1));states.append(h)
        if trace:tape={key:t.stack(seq).unflatten(0,(n,self.J)) for key,seq in tape.items()}
        return t.stack(states,-2),t.stack(vs,-2),tape
    def apply(self,e,undo=False):
        w=self.blocks[e.j]['up'];old,new=(e.after,e.before) if undo else (e.before,e.after)
        assert e.after==bf(e.after) and float(w[e.row,e.col])==old
        w[e.row,e.col]=new
