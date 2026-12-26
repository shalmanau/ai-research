"""AQ. Exact rowwise causal 2x2x2 factorial, no gradients and no new weights.
Run from project root, after caching the model and AQ inputs.
    python literature/check_aq_paths.py check
    python literature/check_aq_paths.py validation pg
"""
from pathlib import Path
import csv, sys, os, time, json, hashlib, argparse
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'native'))
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch as t
import torch.nn.functional as F
from localtime import complete,qkv
from llama import Llama
from texts import tokens
from longtexts import examples,digest
from test_cache import tiny
from scheduler_controls import early

LABELS=tuple(f'{v:03b}' for v in range(8))
FACTORS=[tuple(map(int,z)) for z in LABELS]

def repeated(q,a):
    return a.repeat_interleave(q.size(1)//a.size(1),dim=1)

def at_queries(m,x,j,idx):
    # qkv for independently propagated queries at their absolute positions.
    stem='model.layers.layers.'+str(j)+'.'
    u=m.norm(x,stem+'input_layernorm')
    c,s=m.cs[idx],m.sn[idx]
    def proj(w):
        a=m.linear(u,stem+'self_attn.'+w+'_proj')
        a=a.view(len(x),x.shape[1],-1,m.d).transpose(1,2)
        if w=='v':return a
        l,r=a.chunk(2,-1)
        return t.cat([l*c-r*s,r*c+l*s],-1)
    return proj('q'),proj('k'),proj('v')

def receiver(q,k,v,history_k,history_v,idx,bits):
    # q,k,v: (hybrid, heads, rows, dim) for the readout positions only.
    # History tensors: (raw/lead, kv heads, sequence, dim), slot zero selects separately.
    edited=[]
    for a,(key0,value0,relay) in enumerate(bits):
        # Keep KV in groups and group query heads accordingly.
        H=history_k.shape[1]
        l,n,d=q.shape[1:]
        query=q[a].reshape(H,l//H,n,d)
        keys=history_k[relay][:,None]
        vals=history_v[relay][:,None]
        scores=query@keys.transpose(-1,-2)
        diag=(query*k[a,:,None]).sum(-1)
        scores[...,0]=(query*history_k[key0,:,None,:1]).sum(-1)
        ar=t.arange(n,device=q.device)
        scores[...,ar,idx]=diag
        scores.mul_(d**-.5)
        scores.masked_fill_(t.arange(scores.shape[-1],device=q.device)[None,:]>idx[:,None],-t.inf)
        prob=scores.softmax(-1)
        p0=prob[...,:1].clone()
        ps=prob[...,ar,idx,None]
        prob[...,0]=0
        prob[...,ar,idx]=0
        attended=prob@vals+p0*history_v[value0,:,None,:1]+ps*v[a,:,None]
        edited.append(attended.reshape(l,n,d))
    return t.stack(edited)

def endpoints(m,x,k):
    src=x[:,:1]
    for i in range(m.L-k):src=m.step(src,None,i)
    return t.cat([x,t.cat([src,x[:,1:]],1)])

@t.inference_mode()
def paired(m,ids,idx,k=8,check_ends=False):
    """Outputs in lexicographic K,V,R order, plus full teacher readout."""
    assert ids.ndim==2 and len(ids)==1 and 0<int(idx.min())<=int(idx.max())<ids.shape[1]
    assert 0<k<m.L
    x,_=m.enter(ids)
    h=endpoints(m,x,k)
    bits=FACTORS if check_ends else FACTORS[1:-1]
    rx=x[:,idx].expand(len(bits),-1,-1)
    for step in range(k):
        for j in range(m.core):
            q,a,b=qkv(m,h,j,0)
            q1,a1,b1=at_queries(m,rx,j,idx)
            values=receiver(q1,a1,b1,a,b,idx,bits)
            rx=complete(m,rx,j,values)
            base=F.scaled_dot_product_attention(q,repeated(q,a),repeated(q,b),is_causal=True)
            h=complete(m,h,j,base)
    if check_ends:
        err=rel(m.exit(rx[[0,-1]]),m.exit(h[:,idx]))
        assert err<4e-4,err
        print('independently recomputed 000/111 max joint normwise relative error',err,flush=True)
    else:
        rx=t.cat([h[:1,idx],rx,h[1:,idx]])
    z=h[:1]
    for i in range(k,m.L):z=m.step(z,None,i)
    return m.exit(t.cat([rx,z[:,idx]]))

def rel(a,b):
    return float((a-b).double().norm()/b.double().norm())

@t.inference_mode()
def one(m,ids,i,bits,k=8):
    """Independent, slow, intervention on one recipient using a full causal attention mask.
    Source row is clamped separately at each block, so its update is immaterial.
    """
    base,_=m.enter(ids)
    donors=endpoints(m,base,k)[:,:1]
    h=base
    key0,value0,r=bits
    n=ids.shape[1]
    es=t.arange(n,device=ids.device)
    use_k=t.where(es==i,key0,r)
    use_v=t.where(es==i,value0,r)
    mask=t.triu(t.ones(n,n,dtype=t.bool,device=es.device),1)
    for step in range(k):
        for j in range(m.core):
            Q,K,V=qkv(m,h,j,0)
            qd,kd,vd=qkv(m,donors,j,0)
            variants=[]
            # Row-by-row explicit source splice, including recomputation of attention.
            for row in range(n):
                ka=t.cat([kd[use_k[row]:use_k[row]+1],K[:,:,1:]],2)
                va=t.cat([vd[use_v[row]:use_v[row]+1],V[:,:,1:]],2)
                score=Q[:,:,row:row+1]@repeated(Q,ka).transpose(-1,-2)/(m.d**.5)
                out=score.masked_fill(mask[row],-t.inf).softmax(-1)@repeated(Q,va)
                variants.append(out)
            h=complete(m,h,j,t.cat(variants,2))
            donors=complete(m,donors,j,repeated(qd,vd))
    return m.exit(h[:,i])[0]

@t.inference_mode()
def audit(m,real=False):
    t.manual_seed(694113)
    ids=t.randint(0,len(m.E),(1,12 if real else 11),device=m.dev)
    idx=t.tensor([1,4,5,9],device=m.dev)
    got=paired(m,ids,idx,8,True)
    baseline=m.trajectory(ids)[0]
    lead=early(m,baseline[0],8)
    expected=t.cat([m.exit(y[:,idx]) for y in (baseline[8],lead,baseline[10])])
    e=rel(got[[0,7,8]],expected)
    assert e<3.e-4,e
    print('model',m.D,'000/111/full vs unmodified implementation',e,flush=True)
    if real:return
    worst=0.
    for j,bits in enumerate(FACTORS):
        for z,i in enumerate(idx):
            err=rel(got[j,z],one(m,ids,int(i),bits))
            worst=max(worst,err)
    print('rowwise vs explicit 32 interventions',worst,flush=True)
    assert worst<2.e-5
    # Position 1 has no relay. Future tokens have no effect.
    assert rel(got[0:8:2,0],got[1:8:2,0])<2.e-5
    alt=ids.clone()
    alt[:,6:]=t.randint(0,len(m.E),alt[:,6:].shape,device=ids.device)
    ag=paired(m,alt,idx)
    assert rel(got[:,:3],ag[:,:3])<2.e-5
    print('empty middle and no look-ahead checked',flush=True)

@t.inference_mode()
def readout(m,a,trg,chunk=32):
    # (9,selected,V) would consume 0.6GB+ in one go.
    values=[]
    for i in range(0,len(trg),chunk):
        p=a[:,i:i+chunk]
        y=trg[i:i+chunk]
        lp=m.unembed(p[-1]).log_softmax(-1)
        pt=lp.exp()
        best=lp.argmax(-1)
        modes=[]
        for v in p:
            lq=m.unembed(v).log_softmax(-1)
            pred=lq.argmax(-1)
            modes.append(t.stack([(pt*(lp-lq)).sum(-1),-lq.gather(1,y[:,None])[:,0],
                        (best==pred).float(),(y==pred).float()],-1))
        values.append(t.stack(modes))
    allm=t.cat(values,1)
    assert t.isfinite(allm).all()
    assert (allm[-1,:,0]==0).all() and (allm[-1,:,2]==1).all()
    assert float(allm[:,:,0].min())>-.0002
    return allm.cpu().numpy()

def positions(tag,b):
    if tag=='validation':return np.arange(4,127)
    g=np.random.default_rng(58224+b)
    short=np.sort(g.choice(np.arange(4,127),32,replace=False))
    long=np.sort(g.choice(np.arange(1024,2047),96,replace=False))
    return np.concatenate([short,long])

def run(m,tag,n=0):
    if tag=='validation':
        arr=tokens(m,tag,6,128)
        n=n or 6
    elif tag=='pg':
        arr,meta=examples(m.tok,tag)
        sig=json.loads((ROOT/'reports/native/long-data/pg.json').read_text())
        assert meta==sig
        n=n or 8
    else:raise KeyError(tag)
    dest=OUT/f'aq-{tag}-paths.npz'
    token_sha=digest(arr)
    ys=[];loc=[]
    if dest.exists():
        with np.load(dest) as f:
            assert f['token_sha'].item()==token_sha and f['labels'].tolist()==list(LABELS)+['teacher']
            ys=list(f['stats'])
            loc=list(f['position'])
            assert all(np.array_equal(positions(tag,j),q) for j,q in enumerate(loc))
            assert len(loc)==len(ys)
            print('resuming',tag,len(loc),'completed',flush=True)
    for row in range(len(ys),n):
        st=time.monotonic()
        x=t.tensor(arr[row],device=m.dev)
        idx=positions(tag,row)
        at=t.as_tensor(idx,device=m.dev)
        pred=paired(m,x[None,:-1],at,8,False)
        data=readout(m,pred,x[at+1])
        loc.append(idx);ys.append(data)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,stats=np.stack(ys),position=np.stack(loc),token_sha=token_sha,
                        labels=np.array(list(LABELS)+['teacher']),axes=np.array(['kl','nll','agree','accuracy']))
        os.replace(tmp,dest)
        print(tag,token_sha,row+1,len(idx),'seconds',round(time.monotonic()-st,2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='+',choices=['check','real-check','validation','pg'])
    parser.add_argument('--limit',type=int,default=0,help='stop after this many complete items per split')
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    t.set_num_threads(1)
    t.manual_seed(2224)
    m=None
    for action in args.action:
        if action=='check':
            audit(tiny())
            continue
        if m is None:m=Llama(args.device)
        if action=='real-check':audit(m,True)
        else:run(m,action,args.limit)

if __name__=='__main__':main()
