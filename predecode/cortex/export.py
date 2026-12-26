"""Corpus-side hidden states for open decoder LMs, stored locally. No token alignment."""
import sys,os,math,time,hashlib
import numpy as np,torch as t,torch.nn.functional as F
import pyarrow.parquet as pq
from pathlib import Path
import runs.english as reader
t.set_num_threads(1)
BASE=Path('cache/cortex')
def corpus(language):
    if language in ('wiki','valid','test','news'):
        src={'wiki':'train','valid':'validation','test':'test','news':'news'}[language]
        p=Path('cache/w2-'+src+'.parquet')
        if not p.exists():
            import runs.ring as rg
            yield from rg.get(src);return
        for b in pq.ParquetFile(p).iter_batches(batch_size=2048,columns=['text']):
            for x in b[0].to_pylist():
                if x.strip():yield x
    else:
        p=Path('cache/'+language+'.parquet')
        if not p.exists():reader.sample(language,64)
        seen=set()
        for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['context']):
            for x in b[0].to_pylist():
                if x.strip() and x not in seen:
                    seen.add(x);yield x
def encoded(m,lang,n,offset=0,T=128):
    size=n*T+offset
    ids=[]
    for s in corpus(lang):
        ids.extend(m.tok.encode(s.strip()+'\n',add_special_tokens=False).ids)
        if len(ids)>=size:break
    assert len(ids)>=size
    return t.tensor(ids[offset:size],device=m.dev).reshape(n,T)
def block(m,x,i):
    a=f'layers.{i}.';b=a+'self_attn.'
    B,T,D=x.shape;dtype=m.E.dtype
    def linear(y,n):
        return F.linear(y.to(dtype),m.w[n+'.weight'],m.w.get(n+'.bias'))
    z=m.norm(x,a+'input_layernorm')
    def qkv(c):
        v=linear(z,b+c+'_proj').view(B,T,-1,m.d).transpose(1,2)
        if c=='v':return v
        if m.hasq:v=m.norm(v,b+c+'_norm').to(dtype)
        l,r=v.chunk(2,-1)
        return v*m.cs[:T]+t.cat([-r,l],-1)*m.sn[:T]
    q,k,v=qkv('q'),qkv('k'),qkv('v')
    r=m.H//m.K
    att=F.scaled_dot_product_attention(q,k.repeat_interleave(r,1),v.repeat_interleave(r,1),is_causal=True)
    x=x+linear(att.transpose(1,2).reshape(B,T,m.H*m.d),b+'o_proj').float()
    z=m.norm(x,a+'post_attention_layernorm')
    x=x+linear(F.silu(linear(z,a+'mlp.gate_proj'))*linear(z,a+'mlp.up_proj'),a+'mlp.down_proj').float()
    return x
def advance(m,x,start=0,end=None):
    for i in range(start,m.L if end is None else end):x=block(m,x,i)
    return x
def outfile(model,lang,layer,offset=0):
    return BASE/f'{model}-{lang}-{layer}-{offset}.npy'
@t.inference_mode()
def scan(m,lang,layers,n=32,offset=0,bs=4):
    BASE.mkdir(parents=True,exist_ok=True)
    out={}
    start=time.monotonic()
    inp=encoded(m,lang,n,offset)
    for k in layers:
        p=outfile(m.tag,lang,k,offset)
        if p.exists() and len(np.load(p,mmap_mode='r'))>=n:continue
        out[k]=np.lib.format.open_memmap(BASE/(p.name+'.part'),mode='w+',dtype='float16',shape=(n,inp.shape[1],m.E.shape[1]))
    if not out:return
    print(m.tag,lang,layers,n,offset,hashlib.sha256(inp.cpu().numpy().tobytes()).hexdigest(),flush=True)
    for j in range(0,n,bs):
        ids=inp[j:j+bs]
        x=m.E[ids].float()
        for i in range(max(out)+1):
            if i in out:
                z=x.half().cpu().numpy()
                assert np.isfinite(z).all()
                out[i][j:j+len(ids)]=z
            if i<max(out):x=block(m,x,i)
        if j==0 or (j+bs)%16==0:print(lang,j+len(ids),round(time.monotonic()-start,1),flush=True)
    for k,a in out.items():
        a.flush();p=outfile(m.tag,lang,k,offset);(BASE/(p.name+'.part')).replace(p)
def run(tag,langs,n,layers,offset=0):
    start=time.monotonic()
    reader.dtype=t.float32
    m=reader.Decoder(tag,'cpu')
    print('loading',time.monotonic()-start,flush=True)
    for lang in langs:scan(m,lang,layers,n,offset)
if __name__=='__main__': run(sys.argv[1],sys.argv[2].split(','),int(sys.argv[3]),list(map(int,sys.argv[4].split(','))),*map(int,sys.argv[5:]))
