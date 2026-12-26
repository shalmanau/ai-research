"""A first-slot cache for two public recurrent-depth language models. No training or remote code.

Use --download to get a model, --mode compare to compare budgets, and --verify to
test equivalence of the constant prefix with a single ordinary batched forward pass.
Pass --text more than once to reuse the prefix. All modes use greedy generation.
"""
import argparse,sys,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import torch as t
import bos_switch
import first_slot
import single_weight
from infer import Runtime
from ouro_stream import Cached
STATIC=('bos','patch','dense','one','minus','zero')
OTHERS=('raw','full','lead')
ALL=OTHERS+STATIC
DIR=Path(__file__).absolute().parent
SHA={'muon':'e0c7de18251ee4194ae812b1661efb8ce703f1fc2f284cb012fcbc277e9a8bce',
     'ouro':'86c85847ff6b40dde3b43fec4a504f9a91ef964c53f679ffa7ac4ad282fc29f7'}
def vector(tag,device='cpu'):
    raw=(DIR/f'mean-{tag}.bf16').read_bytes()
    if len(raw)!=3072 or hashlib.sha256(raw).hexdigest()!=SHA[tag]:raise ValueError('bad prefix file')
    v=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4')
    return t.as_tensor(v,device=device)
def synchronize(dev):
    if str(dev).startswith('cuda'):t.cuda.synchronize(dev)
def clock(dev):synchronize(dev);return time.perf_counter()
def runtime(m,tag,length,depth,b=1,advance=False):
    if tag=='muon':r=Runtime(m,k=depth,cue='lead' if advance else 'normal')
    else:r=Cached(m,depth,2 if advance else 0)
    r.allocate(b,length)
    return r
def storage(r):return r.cache if isinstance(r,Runtime) else r.kv
class Alias:
    """An isolated read-only embedding view. Preserve other rows and other requests."""
    def __init__(self,E,row,val):self.E=E;self.row=row;self.val=val;self.dtype=val.dtype
    def __getitem__(self,ids):
        return t.where((ids==self.row).unsqueeze(-1),self.val,self.E[ids])
def override(m,tag,value):
    q=copy.copy(m);k='E' if tag=='muon' else 'embedding'
    setattr(q,k,Alias(getattr(m,k),bos_switch.DEFAULTS[tag]['row'],value))
    return q

class Prefix:
    def __init__(self,tag,m,tok,mode):
        if mode not in ALL:raise ValueError(mode)
        self.tag=tag;self.tok=tok;self.original=m;self.dev=m.dev;self.mode=mode;self.net=m
        self.depth=m.L if mode=='full' else (8 if tag=='muon' else 3)
        self.eos=m.eos if tag=='muon' else 1
        self.nslot=int(mode in STATIC)
        self.bos=bos_switch.DEFAULTS[tag]['row']
        self.table=None
        self.init_time=0.
        if self.nslot:self.initialize()
    @t.inference_mode()
    def initialize(self):
        base=self.original
        v=vector(self.tag,self.dev)
        start=clock(self.dev)
        bos=(base.E if self.tag=='muon' else base.embedding)[self.bos].clone()
        info=bos_switch.DEFAULTS[self.tag]
        if float(bos[info['column']])!=info['old']:raise ValueError('Requires the original embedding table')
        if self.mode in ('bos','patch'):
            v=bos
            if self.mode=='patch':v[info['column']]=info['new']
        elif self.mode=='one':
            j=int(v.abs().argmax());v=t.zeros_like(v).scatter(0,t.tensor([j],device=v.device),v[j:j+1])
        elif self.mode=='minus':v[v.abs().argmax()]=0.
        elif self.mode=='zero':v=t.zeros_like(v)
        elif self.mode!='dense':raise ValueError(self.mode)
        # For a real matrix edit every occurrence of the BOS row is changed. Soft prefixes
        # only affect the extra first position and never change token lookup for the input.
        if self.mode=='patch':self.net=override(base,self.tag,v)
        self.entry=v
        isolated=override(base,self.tag,v)
        r=runtime(isolated,self.tag,1,self.depth)
        r.consume(t.tensor([[self.bos]],device=self.dev))
        self.table=storage(r)
        self.init_time=clock(self.dev)-start
    @t.inference_mode()
    def new(self,batch,length):
        if not (1<=length and self.nslot+length<=2048):
            raise ValueError('The total length, including prefix and generated tokens, must fit in 2048 positions')
        r=runtime(self.net,self.tag,self.nslot+length,self.depth,batch,self.mode=='lead')
        if self.nslot:
            storage(r)[...,:1,:].copy_(self.table)
            if self.tag=='muon':r.p=1
            else:r.pos=1
        return r
    def read(self,x):
        return self.net.unembed(x) if self.tag=='muon' else self.net.logits(x)
    @t.inference_mode()
    def verify(self,ids):
        if not self.nslot:raise ValueError('Only constant prefixes have a static cache')
        if ids.ndim!=2 or ids.shape[1]<2:raise ValueError('Need at least two input tokens for the cache test')
        # Construct the explicit one-shot reference with the actual modified embedding.
        # Internal BOS may only alias the virtual slot if the full embedding matrix is edited.
        if self.mode not in ('patch','bos') and (ids==self.bos).any():
            raise ValueError('Please use a plain-text verification prompt without a BOS inside it')
        inline=override(self.original,self.tag,self.entry)
        full=t.cat((ids.new_full((len(ids),1),self.bos),ids),1)
        ref=runtime(inline,self.tag,full.shape[1],self.depth,len(ids))
        y=self.read(ref.consume(full)[:,1:])
        cache=self.new(len(ids),ids.shape[1])
        z=self.read(t.cat([cache.consume(ids[:,:1]),cache.consume(ids[:,1:])],dim=1))
        rel=float(((y-z).norm(dim=-1)/y.norm(dim=-1).clamp(min=1.e-9)).max())
        matches=int((y.argmax(-1)==z.argmax(-1)).sum())
        if rel>.0004 or matches!=ids.numel():raise ArithmeticError((self.mode,rel,matches,ids.numel()))
        return dict(mode=self.mode,batch=len(ids),time=ids.shape[1],matches=matches,rel=rel,logits=y.numel())
    @t.inference_mode()
    def complete(self,text,n=1,top=5):
        if not text or not 1<=top<=50 or n<1:raise ValueError('Empty prompt, invalid number of tokens or top count')
        ids=self.tok.encode(text,add_special_tokens=False).ids
        if not ids:raise ValueError('Empty encoded prompt')
        x=t.tensor([ids],device=self.dev)
        generated=[];first=None
        start=clock(self.dev)
        rt=self.new(1,len(ids)+n-1)
        for i in range(n):
            logit=self.read(rt.consume(x)[:,-1]).squeeze(0)
            if i==0:first=logit.clone()
            x=logit.argmax().view(1,1)
            token=int(x[0,0]);generated.append(token)
            if token==self.eos or token>=self.tok.get_vocab_size():break
        elapsed=clock(self.dev)-start
        pred,win=first.softmax(-1).topk(top)
        word=lambda ids:self.tok.decode(ids,skip_special_tokens=False)
        best=[dict(id=k,text=word([k]),prob=p) for k,p in zip(win.tolist(),pred.tolist())]
        return dict(mode=self.mode,model=self.tag,prompt=text,input_tokens=len(ids),depth=self.depth,
                    extra_positions=self.nslot,prefix_bytes=self.table.numel()*self.table.element_size() if self.nslot else 0,
                    request_kv_bytes=storage(rt).numel()*storage(rt).element_size(),elapsed=elapsed,first=best,
                    ids=generated,extension=word(generated),full_text=word(ids+generated)),first.cpu()

def open_model(tag,path,download,device):
    if tag=='muon':
        m=single_weight.Decoder(path or single_weight.DEFAULT,device,download)
        return m,m.tok
    return first_slot.load(path or first_slot.DEFAULT,download,device)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=['muon','ouro'],default='muon')
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--text',action='append')
    parser.add_argument('--tokens',type=int,default=1)
    parser.add_argument('--top',type=int,default=5)
    parser.add_argument('--mode',choices=list(ALL)+['compare','all'],default='compare')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--json',action='store_true')
    a=parser.parse_args()
    t.set_num_threads(a.threads)
    t.backends.cuda.matmul.allow_tf32=False
    m,tok=open_model(a.model,a.weights,a.download,a.device)
    prompts=a.text or ['The capital of France is']
    cases={'compare':('raw','bos','patch','dense','lead','full'),'all':ALL}.get(a.mode,(a.mode,))
    output=dict(versions=dict(torch=t.__version__),model=a.model,measurements=[],verification=[])
    for case in cases:
        runner=Prefix(a.model,m,tok,case)
        if a.verify and runner.nslot:
            idx=tok.encode(prompts[0],add_special_tokens=False).ids[:16]
            probe=t.tensor([idx],device=a.device)
            output['verification'].append(runner.verify(probe))
        obs=[]
        for prompt in prompts:
            row,_=runner.complete(prompt,a.tokens,a.top)
            obs.append(row)
            if not a.json:
                print(f"{case:6}  {row['depth']} loops   {row['full_text']!r}",flush=True)
                print(' | '.join(f"{r['text']!r} {100*r['prob']:.3f}%" for r in row['first']),flush=True)
        output['measurements'].append(dict(mode=case,setup_seconds=runner.init_time,examples=obs))
    if a.json:print(json.dumps(output,ensure_ascii=False,allow_nan=False))
    elif a.verify:print('Constant cache checks',output['verification'])
if __name__=='__main__':main()
