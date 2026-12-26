"""Independent JAX implementation, no Torch dependency at runtime."""
from pathlib import Path
import math, json, os, time, threading, hashlib, requests, struct
import numpy as np
import jax
import jax.numpy as j
from ml_dtypes import bfloat16
from tokenizers import Tokenizer
import pyarrow.parquet as pq
cache=Path('cache')
jax.config.update('jax_default_matmul_precision','highest')
def fetch(url,local):
    p=cache/local
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return p
    for attempt in range(5):
        try:
            with requests.get('https://huggingface.co/'+url,timeout=140,stream=True) as r:
                r.raise_for_status()
                tmp=p.with_suffix('.partial'+str(threading.get_ident()))
                with tmp.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
                tmp.replace(p)
            return p
        except Exception as e:
            print('fetch retry',local,type(e).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
MODELS={
 'tiny':('HuggingFaceTB/SmolLM2-135M-Instruct','12fd25f77366fa6b3b4b768ec3050bf629380bac',1),
 'raw':('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2',1),
 'qbase':('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987',1),
 'q05':('Qwen/Qwen2.5-0.5B-Instruct','7ae557604adf67be50417f59c2c2f167def9a775',1),
 'sm':('HuggingFaceTB/SmolLM2-360M-Instruct','a10cc1512eabd3dde888204e902eca88bddb4951',1),
 'q15':('Qwen/Qwen2.5-1.5B-Instruct','989aa7980e4cf806f80c7fef2b1adb7bc71aa306',1),
 'sm17':('HuggingFaceTB/SmolLM2-1.7B-Instruct','31b70e2e869a7173562077fd711b654946d38674',1),
 'q3':('Qwen/Qwen2.5-3B-Instruct','aa8e72537993ba99e69dfaafa59ed015b17504d1',2),
 'q4':('Qwen/Qwen3-4B-Instruct-2507','cdbee75f17c01a7cc42f958dc650907174af0554',3),
}
SETS=dict(wiki='train',valid='validation',test='test',news='news')
def raw(lang):
    if lang in SETS:
        s=SETS[lang]
        url='fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet' if lang=='news' else 'Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'+s+'-00000-of-00001.parquet'
        name='w2-'+s+'.parquet';column='text'
    else:
        if lang=='sber':url='kuznetsoffandrey/sberquad/resolve/deb870ee29b280657470f2c3851e9b23899fdbc3/sberquad/validation-00000-of-00001.parquet'
        else:
            assert lang.startswith('x-')
            url='google/xquad/resolve/51adfef1c1287aab1d2d91b5bead9bcfb9c68583/xquad.'+lang[2:]+'/validation-00000-of-00001.parquet'
        name=lang+'.parquet';column='context'
    p=fetch('datasets/'+url,name);seen=set()
    for b in pq.ParquetFile(p).iter_batches(batch_size=512,columns=[column]):
        for s in b[0].to_pylist():
            if not s.strip():continue
            if column=='context':
                if s in seen:continue
                seen.add(s)
            yield s
def encoded(m,lang,n,offset=0,T=128):
    size=n*T+offset
    if lang=='random':
        # No special symbols and no prompt format.
        idx=np.random.default_rng(202612266).integers(0,m.tok.get_vocab_size(with_added_tokens=False),size,dtype=np.int64)
    else:
        idx=[]
        for s in raw(lang):
            idx.extend(m.tok.encode(s.strip()+'\n',add_special_tokens=False).ids)
            if len(idx)>=size:break
        assert len(idx)>=size
    return np.array(idx[offset:size],dtype=np.int64).reshape(n,T)
def tensorstore(path):
    dtypes=dict(BF16=bfloat16,F16=np.float16,F32=np.float32)
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];assert 0<n<1<<26
        head=json.loads(f.read(n))
    mm=np.memmap(path,mode='r',dtype='uint8')
    for key,v in head.items():
        if key=='__metadata__':continue
        dtype=dtypes[v['dtype']]
        a,b=v['data_offsets'];assert 0<=a<=b<=len(mm)-n-8
        yield key.removeprefix('model.'), mm[8+n+a:8+n+b].view(dtype).reshape(v['shape'])
def norm(x,w,eps):return x*jax.lax.rsqrt((x*x).mean(-1,keepdims=True)+eps)*w
def dense(z,W,key):
    return z@W[key+'.weight'].T+W.get(key+'.bias',0.)
def layer(x,W,cs,sn,eps,d):
    B,T,D=x.shape
    z=norm(x,W['input_layernorm.weight'],eps)
    def proj(c):
        y=dense(z,W,'self_attn.'+c+'_proj').reshape(B,T,-1,d).transpose(0,2,1,3)
        if c=='v':return y
        key='self_attn.'+c+'_norm.weight'
        if key in W:y=norm(y,W[key],eps)
        a,b=j.split(y,2,-1)
        return y*cs+j.concatenate([-b,a],-1)*sn
    q,k,v=map(proj,'qkv');r=q.shape[1]//k.shape[1]
    k=j.repeat(k,r,1);v=j.repeat(v,r,1)
    scores=(q@k.swapaxes(2,3))*(1./math.sqrt(d))
    a=j.arange(T)
    att=jax.nn.softmax(j.where(a[:,None]>=a[None,:],scores,-j.inf),-1)
    a=(att@v).transpose(0,2,1,3).reshape(B,T,-1)
    x=x+dense(a,W,'self_attn.o_proj')
    z=norm(x,W['post_attention_layernorm.weight'],eps)
    u=jax.nn.silu(dense(z,W,'mlp.gate_proj'))*dense(z,W,'mlp.up_proj')
    return x+dense(u,W,'mlp.down_proj')
class Model:
    def __init__(self,tag,T=128):
        self.tag=tag;self.T=T
        rep,rev,pieces=MODELS[tag]
        path=lambda f:fetch(rep+'/resolve/'+rev+'/'+f,rep.split('/')[1]+'/'+f)
        self.tok=Tokenizer.from_file(str(path('tokenizer.json')))
        cfg=json.loads(path('config.json').read_text())
        self.w={};self.sha=[]
        for i in range(1,pieces+1):
            p=path('model.safetensors' if pieces==1 else f'model-{i:05d}-of-{pieces:05d}.safetensors')
            self.w.update(dict(tensorstore(p)))
            self.sha.append(digest(p))
        self.E=self.w['embed_tokens.weight']
        self.head=self.w.get('lm_head.weight',self.E)
        self.L=cfg['num_hidden_layers'];self.D=cfg['hidden_size']; self.eps=cfg['rms_norm_eps']
        self.d=cfg.get('head_dim',self.D//cfg['num_attention_heads'])
        fr=1./(np.float32(cfg['rope_theta'])**(np.arange(0,self.d,2,dtype='f')/self.d))
        angle=np.tile(np.outer(np.arange(T,dtype='f'),fr),(1,2))
        self.cs,self.sn=np.cos(angle),np.sin(angle)
        self.step=jax.jit(lambda x,w:layer(x,w,self.cs,self.sn,self.eps,self.d))
        print('loaded',tag,self.D,self.L,self.d,self.sha,flush=True)
    def weights(self,i):
        a=f'layers.{i}.'
        return {k[len(a):]:v.astype('f') for k,v in self.w.items() if k.startswith(a)}
    def forward(self,x,start,stop,bs=24,save=None,wanted=()):
        for i in range(start,stop):
            w=jax.device_put(self.weights(i))
            x=np.concatenate([np.asarray(self.step(x[k:k+bs],w)) for k in range(0,len(x),bs)])
            if save is not None and i+1 in wanted:save(x,i+1)
        return x
def ids_sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def result(m,x,s,ids,dest,i):
    v=x.astype('float16');assert np.isfinite(v).all()
    np.save(dest/f'{m.tag}-{s}-{i}-0.npy',v)
    return dict(model=m.tag,sha=m.sha,source=s,shape=v.shape,layer=i,input=ids_sha(ids),output=ids_sha(v))
def probe(tag,dest,n=48,layers=None,langs=('wiki','news','sber','random'),bs=24):
    tic=time.monotonic();m=Model(tag);layers=layers or [m.L//2];dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    ids=[encoded(m,s,n) for s in langs]
    manifest=[]
    def record(mat,i):
        for s,x,u in zip(langs,np.split(mat,len(langs)),ids):
            r=result(m,x,s,u,dest,i);manifest.append(r)
            print(s,i,x.shape,r['input'],round(time.monotonic()-tic,2),flush=True)
        (dest/(tag+'-manifest.json')).write_text(json.dumps(manifest,indent=2))
    m.forward(m.E[np.concatenate(ids)].astype('f'),0,max(layers),bs,record,layers)
def verify(tag='q05',lang='wiki',i=12,n=2):
    print(jax.__version__,jax.devices(),flush=True)
    m=Model(tag);ids=encoded(m,lang,n)
    x=m.forward(m.E[ids].astype('f'),0,i,n)
    y=np.load(f'cache/cortex/{tag}-{lang}-{i}-0.npy',mmap_mode='r')[:n].astype('f')
    print(tag,lang,ids_sha(ids),i,'relative',np.linalg.norm(y-x)/np.linalg.norm(y),'max',np.abs(y-x).max(),flush=True)
    assert np.linalg.norm(y-x)/np.linalg.norm(y)<.001
if __name__=='__main__':verify()
