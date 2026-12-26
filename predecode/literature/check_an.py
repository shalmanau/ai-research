"""AN mechanism check. Pure NumPy, CPU, existing activations and 4 tensors of block 0.
Run from project root, after native/clockwork.py stash. No downloads or text access.
Protocol, definitions, and scope: literature/an-bound-design.md and an.md.
"""
from pathlib import Path
import math, csv, os, json
from hashlib import sha256
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
B=Path('cache/native')
M=B/'LoopLM-Llama3Arch-2x10-Muon'
OUT=Path(__file__).resolve().parent
SLOTS=(1,2,4,8,16)


def sq(x):return float(x.ravel()@x.ravel())


def angular(A,Y):
    """Minimum-eigenvalue bound, no restrictions on the size of V or logits.
    A and Y have shape (number of queries, value dimension).
    """
    assert A.shape==Y.shape and A.ndim==2
    delta=Y-A
    d2=np.sum(delta**2,axis=1)
    if not d2.any():return 0.
    U=delta/np.sqrt(np.where(d2>0,d2,1.))[:,None]
    D=A-A.mean(0)
    rms=np.sqrt(sq(D)/len(D))
    if rms==0.:return 0.
    I=np.eye(A.shape[1])
    best=0.
    for scale in (.25,1.,4.):
        Z=D/(scale*rms)
        w=d2/(1.+np.sum(Z**2,axis=1))
        PZ=Z-U*np.sum(U*Z,axis=1)[:,None]
        H=np.empty((len(I)+1,len(I)+1))
        H[:-1,:-1]=w.sum()*I-U.T@(w[:,None]*U)
        H[-1,:-1]=H[:-1,-1]=-(w@PZ)
        H[-1,-1]=w@np.sum(PZ**2,axis=1)
        eig=np.linalg.eigvalsh((H+H.T)*.5)[0]
        if eig < -1e-10*d2.sum():raise FloatingPointError(eig)
        best=max(best,eig)
    return best


def rank_bound(A,Y):
    """Right projection into ker(A). Dropping extra null vectors is conservative."""
    m,d=A.shape
    if m>=d:return np.zeros(len(SLOTS))
    E=np.linalg.svd(A,full_matrices=True)[2][m:,:].T
    # In exact arithmetic A@E=0. Subtract the computed residual as a precaution.
    singular=np.linalg.svd((Y-A)@E,compute_uv=False)
    leak=np.linalg.norm(A@E)
    return np.array([max(0.,np.linalg.norm(singular[j:])-leak)**2 for j in SLOTS])


def certify(A,Y,nhead=4):
    assert A.shape==Y.shape and A.shape[0]==nhead and A.ndim==3
    d=A.shape[-1]
    geoms=[];ranks=[]
    for chunks in (1,2,4):
        ag=[];rk=[]
        for a,b in zip(np.array_split(A,chunks),np.array_split(Y,chunks)):
            a=a.reshape(-1,d);b=b.reshape(-1,d)
            ag.append(angular(a,b));rk.append(rank_bound(a,b))
        geoms.append(sum(ag));ranks.append(np.sum(rk,axis=0))
    geom=max(geoms);best=np.max(ranks,axis=0)
    assert np.all(np.diff(best)<=1e-11*max(1.,sq(Y-A)))
    result={'angular':geom,'svd1':best[0]}
    best[0]=max(best[0],geom)
    result.update({f'slots{k}':j for k,j in zip(SLOTS,best)})
    assert best[0]<=sq(Y-A)*(1.+1e-9)+1e-14
    return result


def synthetic():
    rng=np.random.default_rng(12896)
    count=0;worst=0.
    for d,n in ((5,19),(21,4),(42,3)):
        for k in (1,2,4):
            for noise in (0.,1.e-5,.05,.5):
                A=rng.normal(size=(4,n,d))
                weights=rng.dirichlet(np.ones(k+1),size=(4,n))
                V=rng.normal(size=(k,d))
                candidate=weights[:,:,-1:]*A+weights[:,:,:k]@V
                Y=candidate+noise*rng.normal(size=A.shape)
                bound=certify(A,Y)[f'slots{k}']
                excess=(bound-sq(Y-candidate))/max(sq(Y-A),1.e-14)
                worst=max(worst,excess)
                assert excess<1.e-10,(k,excess)
                count+=1
    print('synthetic',count,'max excess/error²',worst)


def weights():
    path=M/'model.safetensors'
    with path.open('rb') as f:
        size=int.from_bytes(f.read(8),'little')
        assert 0<size<64*1024*1024
        header=json.loads(f.read(size))
        def get(name):
            h=header['model.layers.layers.0.'+name+'.weight']
            a,b=h['data_offsets'];assert h['dtype']=='BF16'
            f.seek(8+size+a);data=f.read(b-a)
            print(name,'sha256',sha256(data).hexdigest())
            return (np.frombuffer(data,dtype='<u2').astype('<u4')<<16).view('<f4').astype('d').reshape(h['shape'])
        return [get('input_layernorm')]+[get(f'self_attn.{c}_proj') for c in 'qkv']


def rotary(x,offset,cfg):
    d=x.shape[-1];T=x.shape[-2]
    p=cfg['rope_scaling'];assert p['rope_type']=='llama3'
    f=cfg['rope_theta']**(-np.arange(0,d,2)/d)
    smooth=np.clip((p['original_max_position_embeddings']/(2*np.pi)*f-p['low_freq_factor'])/
                   (p['high_freq_factor']-p['low_freq_factor']),0.,1.)
    f=f*(smooth+(1.-smooth)/p['factor'])
    z=np.outer(np.arange(T)+offset,f)
    c=np.cos(z);s=np.sin(z)
    a,b=np.split(x,2,axis=-1)
    return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)


def projections(x,W,cfg):
    x=x.astype('d')
    u=x/np.sqrt((x*x).mean(-1,keepdims=True)+cfg['rms_norm_eps'])*W[0]
    q,k,v=[(u@w.T).reshape(len(x),-1,128).transpose(1,0,2) for w in W[1:]]
    return q.reshape(3,4,len(x),128),k,v


def logits(q,k):
    t=q.shape[-2];assert k.shape[-2]==t
    dots=(q@k[:,None,:,:].swapaxes(-2,-1))/math.sqrt(q.shape[-1])
    mask=np.arange(t)[:,None]>=np.arange(t)
    return np.where(mask,dots,-np.inf)


def att(scores,v):
    peak=scores.max(-1,keepdims=True)
    raw=np.exp(scores-peak)
    total=raw.sum(-1,keepdims=True)
    return (raw/total)@v[:,None,:,:],peak+np.log(total)


def score(tag,sample,x,W,cfg,rows):
    states={}
    maxrot=0.;maxrecover=0.;maxbound=0.
    for step in (6,8,9,10):
        q,k,v=projections(x[step-1,sample],W,cfg)
        Q=rotary(q,1,cfg);K=rotary(k,1,cfg)
        score1=logits(Q,K);score0=logits(rotary(q,0,cfg),rotary(k,0,cfg))
        mask=np.isfinite(score1)
        maxrot=max(maxrot,np.max(np.abs(score1[mask]-score0[mask])))
        states[step]=Q,K,v,score1
    assert maxrot<1e-9
    for r in (9,10):
        Q,K,V,target=states[r]
        Y,_=att(target,V)
        # Exact one-slot control. Remove real token 0, install its own KV.
        partial,L=att(target[:,:,1:,1:],V[:,1:,:])
        probability=1./(1.+np.exp(L-target[:,:,1:,:1]))
        recovered=partial+probability*(V[:,None,None,0,:]-partial)
        maxrecover=max(maxrecover,np.max(np.abs(recovered-Y[:,:,1:])))
        assert maxrecover<1e-9
        for C in (64,96,112):
            sel=slice(C,127)
            for g in range(3):
                A=partial[g,:,C-1:126]
                truth=Y[g,:,sel]
                bound=certify(A,truth)['slots1']
                maxbound=max(maxbound,bound/max(sq(A-truth),1.e-24))
                assert maxbound<1e-8
            for p in (6,8,r):
                _,kp,vp,_=states[p]
                K2=np.concatenate([kp[:,:C],K[:,C:]],axis=1)
                V2=np.concatenate([vp[:,:C],V[:,C:]],axis=1)
                A,_=att(logits(Q,K2)[:,:,sel],V2)
                if p==r:
                    np.testing.assert_allclose(A,Y[:,:,sel],atol=1.e-10,rtol=1.e-12)
                    continue
                for g in range(3):
                    truth=Y[g,:,sel]
                    row=dict(tag=tag,sample=sample,C=C,p=p,r=r,group=g,
                             energy=sq(truth),error=sq(A[g]-truth))
                    row.update(certify(A[g],truth))
                    rows.append(row)
    print(tag,sample,'max |logit shift|, |recovery error|, exact-slot bound/error²',
          *(f'{x:.3g}' for x in (maxrot,maxrecover,maxbound)),flush=True)


def main():
    synthetic()
    W=weights();rows=[]
    cfg=(M/'config.json').read_bytes()
    print('config.json sha256',sha256(cfg).hexdigest())
    cfg=json.loads(cfg)
    assert cfg['num_attention_heads']==12 and cfg['num_key_value_heads']==3
    assert cfg['head_dim']==128 and not cfg['attention_bias']
    for tag in ('validation','train','noise','blank'):
        path=B/f'path-llama-{tag}-2-128-10-0.npy'
        print(path.name,'sha256',sha256(path.read_bytes()).hexdigest())
        x=np.load(path,mmap_mode='r')
        assert x.shape==(12,2,128,1536)
        for sample in range(2):score(tag,sample,x,W,cfg,rows)
    assert len(rows)==4*2*3*2*2*3
    with (OUT/'an-numeric.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('tag C p r | error/energy | angular svd1 slots1 slots2 slots4 slots8 slots16 (all / error)')
    conditions=dict.fromkeys((a['tag'],a['C'],a['p'],a['r']) for a in rows)
    for t in conditions:
        data=[a for a in rows if (a['tag'],a['C'],a['p'],a['r'])==t]
        assert len(data)==6
        total=lambda k:sum(a[k] for a in data)
        e=total('error')
        print(*t,'|',f"{e/total('energy'):.7g}",'|',
              *(f'{total(k)/e:.7g}' if e else 'undefined' for k in list(rows[0])[8:]))


if __name__=='__main__':main()
