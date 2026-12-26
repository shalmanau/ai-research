"""A single read-only prefix cache, multiple optional depth budgets for continuations.

The first query with the new budget is the last KNOWN ID of the prompt. Its logits
predict the first unknown word. All RoPE positions are absolute and never reset.
"""
from localtime import *
import math,sys

def write_pair(buffer,i,j,a,b,start=0):
    K,V=buffer[i,j].unbind(0)
    end=start+a.shape[2];assert 0<=start<end<=K.shape[2]
    K[:,:,start:end].copy_(a)
    V[:,:,start:end].copy_(b)
    return K[:,:,:end],V[:,:,:end]
def size(buffer):return buffer.numel()*buffer.element_size()
def allocate(m,k,B,T):
    stem='model.layers.layers.0.self_attn.k_proj.weight'
    heads=m.w[stem].shape[0]//m.d
    return t.empty((k,m.core,2,B,heads,T,m.d),device=m.dev,dtype=m.dtype)
def attention(q,pieces,mask,compact):
    if compact and q.shape[2]==1:
        # GQA over paged sources; neither the keys nor the values are expanded into query heads.
        B,H,_,d=q.shape
        r=pieces[-1][0].shape[1]
        q1=q.reshape(B,r,H//r,d)
        scores=[q1@a.transpose(-2,-1) for a,b in pieces]
        dist=t.cat(scores,-1).mul_(1./math.sqrt(d)).softmax(-1)
        masses=dist.split([x.shape[-1] for x in scores],-1)
        out=masses[0]@pieces[0][1]
        for j in range(1,len(masses)):out.add_(masses[j]@pieces[j][1])
        return out.reshape(B,H,1,d)
    if len(pieces)>1:K,V=[t.cat(blocks,dim=2) for blocks in zip(*pieces)]
    else:K,V=pieces[0]
    groups=q.shape[1]//K.shape[1]
    return F.scaled_dot_product_attention(q,K.repeat_interleave(groups,1),V.repeat_interleave(groups,1),
               attn_mask=mask,is_causal=(len(pieces)==1 and q.shape[2]>1 and K.shape[2]==q.shape[2]))
def causal_mask(N,start,dev):
    if not start or N==1:return
    q=t.arange(start,start+N,device=dev)
    return q[:,None]>=t.arange(start+N,device=dev)[None,:]
def guide(m,clock,k,show,B):
    values=slot_sources(m,clock,k,show)
    if clock is None:return None
    return [[(a.expand(B,-1,-1,-1),b.expand(B,-1,-1,-1)) for a,b in plane] for plane in values]
class Context:
    """The prefix can be shared by multiple independent Stream objects. Do not refresh it while decoding."""
    def __init__(self,m,B,N,depth,clock=None,show='active',compact=True):
        assert m.core==2 and m.tag=='llama' and m.dtype==t.float32
        assert B>=1 and N>=1 and 1<=depth<=m.L
        self.B=B;self.N=N;self.depth=depth;self.m=m;self.clock=clock;self.compact=compact
        self.source=guide(m,clock,depth,show,B)
        self.offset=int(clock is not None);self.valid=0
        self.buffer=allocate(m,depth,B,N)
        self.mask=causal_mask(N,self.offset,m.dev)
    @t.inference_mode()
    def prefill(self,ids):
        assert tuple(ids.shape)==(self.B,self.N)
        m=self.m;h=m.E[ids].float()
        for i in range(self.depth):
            for j in range(m.core):
                q,k,v=qkv(m,h,j,self.offset)
                write_pair(self.buffer,i,j,k,v)
                items=[(k,v)] if self.source is None else [self.source[i][j],(k,v)]
                h=complete(m,h,j,attention(q,items,self.mask,self.compact))
        self.valid+=1
        return h
    def fork(self,D,depth,rule='repeat',show='active'):
        return Stream(self,D,depth,rule,show)
class Stream:
    def __init__(self,ctx,D,depth,rule,show):
        m=ctx.m
        assert 1<=depth<=m.L and D>=1 and D+ctx.N+ctx.offset<=len(m.cs)
        self.ctx=ctx;self.k=depth;self.maxlen=D;self.p=0;self.m=m;self.serial=ctx.valid
        self.source=guide(m,ctx.clock,depth,show,ctx.B)
        self.state=allocate(m,depth,ctx.B,D)
        ids=[[(choose(i,depth,ctx.depth,r)) for i in range(depth)] for r in
            (['repeat','end'] if rule=='kv' else ['end','repeat'] if rule=='vk' else [rule,rule])]
        self.sources=[[(ctx.buffer[ids[0][i],j,0],ctx.buffer[ids[1][i],j,1])
                            for j in range(m.core)] for i in range(depth)]
    def rewind(self):
        self.p=0;self.serial=self.ctx.valid
    def cache_bytes(self):
        return size(self.state)+size(self.ctx.buffer)
    @t.inference_mode()
    def consume(self,ids):
        c=self.ctx;m=self.m;B,N=ids.shape
        assert B==c.B and c.valid==self.serial and self.serial>0 and N>0 and self.p+N<=self.maxlen
        start=c.N+c.offset+self.p
        mask=causal_mask(N,start,m.dev)
        h=m.E[ids].float()
        for i in range(self.k):
            for j in range(m.core):
                q,k,v=qkv(m,h,j,start)
                kv=write_pair(self.state,i,j,k,v,self.p)
                pairs=[self.sources[i][j],kv]
                if self.source is not None:pairs.insert(0,self.source[i][j])
                h=complete(m,h,j,attention(q,pairs,mask,c.compact))
        self.p+=N
        return m.exit(h)
    @t.inference_mode()
    def step(self,ids):
        return self.m.unembed(self.consume(ids)[:,-1]).argmax(-1,keepdim=True)
    @t.inference_mode()
    def generate(self,last,count):
        assert last.shape==(self.ctx.B,1) and 1<=count<=self.maxlen
        self.rewind();o=[]
        for _ in range(count):
            last=self.step(last)
            o.append(last)
        return t.cat(o,dim=1)
@t.inference_mode()
def run():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',required=True)
    parser.add_argument('--prompt-depth',type=int,default=8)
    parser.add_argument('--answer-depth',type=int,nargs='+',default=[8,10])
    parser.add_argument('--tokens',type=int,default=16)
    parser.add_argument('--align',choices=['repeat','end','kv','vk','phase'],default='repeat')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--signal',choices=['active','fixed','none'],default='active')
    args=parser.parse_args()
    t.set_num_threads(1)
    if 'cuda' in args.device:t.cuda.set_device(args.device)
    m=Llama(args.device)
    prompt=t.tensor([m.tok.encode(args.text,add_special_tokens=False).ids],device=m.dev)
    if prompt.shape[1]<2:parser.error('Provide at least two tokens')
    past=args.prompt_depth
    clock=None if args.signal=='none' else build_slots(m)['foreign']
    c=Context(m,1,prompt.shape[1]-1,past,clock)
    c.prefill(prompt[:,:-1])
    for next_depth in args.answer_depth:
        q=c.fork(args.tokens,next_depth,args.align,past if args.signal=='fixed' else 'active')
        answer=q.generate(prompt[:,-1:],args.tokens)
        print(f'{past} -> {next_depth} | {q.cache_bytes()} live KV bytes | {m.tok.decode(answer[0].tolist())}')
if __name__=='__main__':run()
