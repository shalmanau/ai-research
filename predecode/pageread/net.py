"""BX small CTC encoder. Only image pixels and integer group IDs enter forward()."""
import torch as t
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path
import os,math
C=Path(os.environ.get('PAGE_DIR','/dev/shm/page'))
t.set_num_threads(1)
def conv(a,b,k=3,stride=1,p=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride=stride,padding=p,bias=False),nn.BatchNorm2d(b),nn.SiLU())
def leave_one(s,g,n):
    totals=s.new_zeros(n,s.size(1)).index_add(0,g,s)
    sizes=t.bincount(g,minlength=n)[g,None]
    return t.where(sizes>1,(totals[g]-s)/(sizes-1).clamp_min(1),s)
class Reader(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        w=width
        self.stem=nn.Sequential(conv(1,w,3,(2,2)),conv(w,w))
        self.base=nn.Sequential(conv(w,2*w,3,(2,1)),conv(2*w,2*w))
        self.delta=nn.Sequential(nn.Linear(4*w,3*w),nn.SiLU(),nn.Linear(3*w,4*w))
        self.top=nn.Sequential(conv(2*w,3*w,(3,3),1,(0,1)),conv(3*w,3*w,(1,5),1,(0,2)),
                               nn.Dropout(.12),nn.Conv2d(3*w,11,1))
    def forward(self,x,g,n,method='self'):
        z=self.stem(x)
        s=t.cat((z.mean((-2,-1)),z.square().mean((-2,-1)).clamp_min(1e-8).sqrt()),1)
        if method=='self':ctx=s
        elif method=='mean':ctx=leave_one(s,g,n)
        elif method=='global':ctx=s.mean(0,keepdim=True).expand_as(s)
        elif method=='shift':
            # Different source page, first shuffled group's context is from last page.
            avg=s.new_zeros(n,s.size(1)).index_add(0,g,s)/t.bincount(g,minlength=n)[:,None].clamp_min(1)
            ctx=avg[(g+1)%n]
        elif method=='blank':ctx=t.zeros_like(s)
        elif method=='all':ctx=s.new_zeros(n,s.size(1)).index_add(0,g,s)[g]/t.bincount(g,minlength=n)[g,None]
        else:raise KeyError(method)
        scale,bias=self.delta(t.cat((s,ctx),1)).chunk(2,dim=1)
        z=self.base(z)*(1.+scale[:,:,None,None])+bias[:,:,None,None]
        return self.top(z).squeeze(2).transpose(1,2).contiguous()
def decode(logits):
    raw=logits.argmax(-1).cpu().numpy()
    return np.array([''.join(str(int(x)-1) for i,x in enumerate(row) if x and (i==0 or row[i-1]!=x)) for row in raw])
def edit(a,b):
    if a==b:return 0
    d=list(range(len(b)+1))
    for j,x in enumerate(a,1):
        p=[j]
        for i,y in enumerate(b,1):p.append(min(d[i]+1,p[i-1]+1,d[i-1]+(x!=y)))
        d=p
    return d[-1]
class Data:
    def __init__(self,split):
        with np.load(C/f'bx-{split}.npz') as raw:
            for k in raw.files:setattr(self,k,raw[k])
        self.views=list(self.scale)
        self.x=t.from_numpy(self.im)
        self.keys,self.g=np.unique(self.doc,return_inverse=True)
        self.docs=[np.where(self.g==i)[0] for i in range(len(self.keys))]
        self.lengths=t.tensor(list(map(len,self.target)),dtype=t.long)
        self.labels=t.zeros((len(self.target),7),dtype=t.long)
        for i,y in enumerate(self.target):self.labels[i,:len(y)]=t.tensor([int(x)+1 for x in y])
        self.uniq=np.array([np.count_nonzero(self.target[idx]==self.target[i])==1 for i,idx in enumerate(self.docs[j] for j in self.g)])
        self.n=len(self.doc)
    def batches(self,seed,size=116):
        order=np.random.default_rng(seed).permutation(len(self.docs))
        start=0;n=0
        for i,j in enumerate(order):
            n+=len(self.docs[j])
            if n>=size and i+3<len(order):
                yield self.batch(order[start:i+1]);start=i+1;n=0
        if start<len(order):yield self.batch(order[start:])
    def batch(self,group):
        ix=np.concatenate([self.docs[i] for i in group])
        g=np.repeat(np.arange(len(group)),[len(self.docs[i]) for i in group])
        assert len(set(self.doc[ix]))==len(group)
        return t.as_tensor(ix),t.as_tensor(g),len(group)
    def fetch(self,ix,g,n,scale):
        if scale is None:
            v=t.randint(0,len(self.views),(n,))
            # 1/3 batches at the predeclared central resolution, shared page scale.
            v=t.where(t.rand(n)<.33,0,v)[g]
        else:v=self.views.index(scale)
        x=1.-self.x[ix,v].float().unsqueeze(1)/255.
        if scale is None:
            x=x*(.72+.56*t.rand(n,1,1,1)[g])
            x=x+(t.rand(n,1,1,1)[g]-.5)*.064
            x=x+.011*t.randn_like(x)
        return x
def ctc(out,y,lengths):
    n,w,c=out.shape
    return F.ctc_loss(out.log_softmax(-1).transpose(0,1),y,t.full((n,),w,dtype=t.long),lengths,zero_infinity=False)
@t.no_grad()
def infer(data,net,method,scale=192,seed=300,bg=False):
    net.eval();buf=[]
    for ix,g,n in data.batches(seed,166):
        x=data.fetch(ix,g,n,scale)
        if bg:x=t.zeros_like(x)
        out=net(x,g,n,method)
        if not buf:logits=t.empty(data.n,*out.shape[1:])
        logits[ix]=out
        buf.extend(ix.tolist())
    assert sorted(buf)==list(range(data.n))
    return logits
