"""Advance one selected embedding along its autonomous orbit before the first exchange."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import math,json,csv,collections,argparse,time,sys,resource,hashlib
import numpy as np
import torch as t
from torch.nn import functional as F
from safetensors.torch import load_file
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'native'))
import source,texts
from llama import Llama
from stories import phases
t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_grad_enabled(False)
parser=argparse.ArgumentParser()
parser.add_argument('--split',default='validation',choices=['validation','test','news'])
parser.add_argument('--rows',type=int,default=2)
parser.add_argument('--length',type=int,default=48)
parser.add_argument('--out',type=Path)
parser.add_argument('--dev',default='cpu')
parser.add_argument('--block',type=int,default=2)
parser.add_argument('--chunk',type=int,default=96)
parser.add_argument('--methods',nargs='+',default=['first1','first2','blend1','scale1','turn1','second1','rest1','all1','foreign1'])
args=parser.parse_args()
OUT=args.out or Path('results/ring/vocabulary')/f'{args.split}-{args.rows}-{args.length}'
OUT.mkdir(exist_ok=True,parents=True)
FIELDS=('agree','accuracy','nll','kl')
class SparseLlama(Llama):
    """Reuse the independently verified shared Llama implementation, map the embedding lazily."""
    def __init__(self,dev):
        self.dev=dev;self.dtype=t.float32
        path=ROOT/'cache'/'native'/source.SOURCES['llama'][0].split('/')[1]
        def get(f):
            p=path/f
            return p if p.exists() else source.get('llama',f)
        self.tok=Tokenizer.from_file(str(get('tokenizer.json')))
        cfg=json.loads(get('config.json').read_text())
        r=cfg['baseloop']
        assert r['input_injection']['type']==r['timestep_conditioning']['type']==r['history_injection']['type']=='none'
        assert r['inference_num_loops']==self.L and r['shared_depth']==2 and r['loop_strategy']=='naive_loop'
        assert cfg['head_dim']==self.d and cfg['hidden_size']==self.D and cfg['rms_norm_eps']==self.eps
        name=get('model.safetensors')
        raw=load_file(name,device='cpu')
        self.E=raw.pop('model.embed_tokens.weight')
        self.head=raw.pop('lm_head.weight').to(device=dev,dtype=t.float32)
        self.w={k:v.to(device=dev,dtype=t.float32) for k,v in raw.items()}
        self.cs,self.sn=phases(self.d,cfg['rope_theta'],max(2048,args.length),dev,cfg['rope_scaling'])
        self.dim=cfg['num_attention_heads'];self.kv=cfg['num_key_value_heads']
        self.count=sum(v.numel() for v in self.w.values())+self.E.numel()+self.head.numel()
    def embed(self,ids):
        return self.E[ids.cpu()].to(device=self.dev,dtype=t.float32)
    def single(self,h):
        # Causal attention at position zero sees one value in every head.
        for j in range(self.core):
            stem='model.layers.layers.'+str(j)+'.'
            y=self.norm(h,stem+'input_layernorm')
            v=self.linear(y,stem+'self_attn.v_proj')
            a=v.view(*v.shape[:-1],self.kv,self.d).repeat_interleave(self.dim//self.kv,dim=-2).flatten(-2)
            h=h+self.linear(a,stem+'self_attn.o_proj')
            y=self.norm(h,stem+'post_attention_layernorm')
            u=F.silu(self.linear(y,stem+'mlp.gate_proj'))*self.linear(y,stem+'mlp.up_proj')
            h=h+self.linear(u,stem+'mlp.down_proj')
        return h

def sample(m,n,T,key):
    p=ROOT/'cache'/f'w2-{key}.parquet'
    if not p.exists():p=texts.data(key)
    raw=pq.read_table(p,columns=['text'],use_threads=False).column(0).to_pylist()
    rng=np.random.default_rng(6259)
    rows=[];names=[]
    for i in rng.permutation(len(raw)):
        ids=m.tok.encode(raw[i].strip(),add_special_tokens=False).ids
        if len(ids)<T:continue
        pos=int(rng.integers(len(ids)-T+1))
        names.append([int(i),pos])
        rows.append(ids[pos:pos+T])
        if len(rows)==n:break
    assert len(rows)==n
    x=t.tensor(rows,dtype=t.long,device=m.dev)
    return x,names,source.sha(p)

def norm(x):return x.norm(dim=-1,keepdim=True).clamp_min(1e-10)
def maxrel(a,b):return float((norm(a-b)/norm(b)).max())
def memory():return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)

def candidates(m,u):
    x=m.embed(u)
    original=x[:,0]
    h1=m.single(x);h2=m.single(h1[:,0])
    ids=t.where(u[:,0]==17,18,17)
    other=m.single(m.embed(ids))
    alt=dict(first1=h1[:,0],first2=h2,blend1=.5*(original+h1[:,0]),
             scale1=original*norm(h1[:,0])/norm(original),turn1=h1[:,0]*norm(original)/norm(h1[:,0]),
             foreign1=other)
    bank={}
    for name in args.methods:
        if name in alt:
            v=x.clone()
            v[:,0]=alt[name]
        elif name=='second1':
            v=x.clone();v[:,1]=h1[:,1]
        elif name=='all1':
            v=h1
        elif name=='rest1':
            v=h1.clone();v[:,0]=original
        else:raise KeyError(name)
        bank[name]=v
    return x,bank

def describe(m,states,reference,weights,u,name):
    x=states
    y=u[:,5:].flatten()
    rows=[];stats=[]
    for d in (8,9,10):
        key=x[d][:,4:-1]
        read=m.exit(key)
        rep=read.flatten(0,1)
        nll=[]
        for i in range(0,len(rep),args.chunk):
            w=y[i:i+args.chunk]
            base=m.unembed(weights[i:i+args.chunk])
            p=base.log_softmax(1)
            raw=m.unembed(rep[i:i+args.chunk])
            q=raw.log_softmax(1)
            choice=raw.argmax(-1)
            v=t.stack([(choice==base.argmax(-1)).float(),(choice==w).float(),
                    -q.gather(1,w[:,None]).squeeze(1),(p.exp()*(p-q)).sum(1)],-1)
            nll.append(v.cpu())
        out=t.cat(nll).view(len(u),u.shape[1]-5,len(FIELDS)).numpy()
        assert np.isfinite(out).all()
        stats.append(out)
        sim=t.stack([F.cosine_similarity(read,m.exit(z[:,4:-1]),dim=-1).mean() for z in reference[1:11]])
        record=dict(method=name,depth=d,**dict(zip(FIELDS,out.astype(float).mean((0,1)))),
                    closest=int(sim.argmax())+1,cos10=float(sim[-1]),norm0=float(norm(x[d][:,0]).mean()))
        for i,v in enumerate(sim):record['cos'+str(i+1)]=float(v)
        rows.append(record)
    return rows,np.stack(stats)

def save(rows,name):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def run():
    start=time.monotonic()
    m=SparseLlama(args.dev)
    u,docs,digest=sample(m,args.rows,args.length,args.split)
    x,bank=candidates(m,u)
    print('model',m.count,'vocabulary',m.head.shape[0],'input',u.shape,'memory MB',memory(),flush=True)
    ref=[x]
    for i in range(12):ref.append(m.step(ref[-1],None,i))
    orbit=[x[:,0]]
    single=[]
    for i in range(12):
        h=m.single(orbit[-1])
        direct=m.step(orbit[-1][:,None],None,i)[:,0]
        single.append(maxrel(h,direct))
        orbit.append(h)
    assert max(single)<1e-4,single
    print('single-token check',max(single),'first native mismatch',max(maxrel(a,b[:,0]) for a,b in zip(orbit,ref)),flush=True)
    vectors=m.exit(ref[10][:,4:-1]).flatten(0,1)
    results,values=describe(m,ref,ref,vectors,u,'native')
    packed={'native':values}
    orbit_rows=[]
    def record(name,z):
        for i,v in enumerate(z[:11]):
            d={'first1':1,'first2':2,'all1':1}.get(name,0)
            target=ref[i+d][:,0]
            comparison=maxrel(v[:,0],target)
            orbit_rows.append(dict(method=name,step=i,reference=i+d,norm=float(norm(v[:,0]).mean()),
                                   cosine=float(F.cosine_similarity(v[:,0],target,dim=-1).mean()),relative=comparison))
        a=packed[name]
        print(name,'acc nll kl',np.round(a.mean((1,2))[:,1:],4).tolist(),
              'memory MB',memory(),'elapsed',round(time.monotonic()-start,1),flush=True)
    record('native',ref)
    for i in range(0,len(bank),args.block):
        names=list(bank)[i:i+args.block]
        initial=t.cat([bank[n] for n in names])
        batches=[initial]
        for j in range(10):batches.append(m.step(batches[-1],None,j))
        for c,name in enumerate(names):
            states=[v[c*len(u):(c+1)*len(u)] for v in batches]
            table,metrics=describe(m,states,ref,vectors,u,name)
            results.extend(table);packed[name]=metrics
            record(name,states)
        save(results,'scores.csv');save(orbit_rows,'orbit.csv')
        np.savez_compressed(OUT/'windows.npz',**packed)
    info=dict(split=args.split,n=args.rows,T=args.length,ids_sha=hashlib.sha256(u.cpu().numpy().tobytes()).hexdigest(),
              docs=docs,corpus_sha=digest,seed=6259,model=source.SOURCES['llama'],parameters=m.count,
              vocab=m.head.shape[0],fields=FIELDS,native_depths=[8,9,10],single_error=max(single),
              maxrss=memory(),elapsed=time.monotonic()-start,torch=t.__version__,block=args.block,
              first_pos_native=max(maxrel(a,b[:,0]) for a,b in zip(orbit,ref)))
    (OUT/'meta.json').write_text(json.dumps(info,indent=2))
    for name,d in [('first1',9),('first2',8)]:
        if name not in packed:continue
        idx=d-8
        delta=(packed['native'][idx,:,:,2]-packed[name][idx,:,:,2]).mean(1)
        reduction=1-packed[name][idx,:,:,3].mean()/packed['native'][idx,:,:,3].mean()
        print(name,'NLL reductions',np.round(delta,4).tolist(),'KL improvement',round(float(reduction),4),flush=True)

if __name__=='__main__':run()
