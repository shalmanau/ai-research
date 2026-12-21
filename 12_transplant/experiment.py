"""Transplant two classes using only old images after separate training."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
from itertools import combinations
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from data import load, ROOT

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
PAIRS=list(combinations(range(10),2))
FPR=.025

def train(seed, x, y, labels, idx, widths=(96,64)):
    torch.manual_seed(seed)
    first,second=widths
    net=nn.Sequential(nn.Linear(196,first),nn.ReLU(),nn.Linear(first,second),nn.ReLU(),nn.Linear(second,len(labels)))
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    images=torch.from_numpy(x[idx])
    lookup=np.full(10,-1)
    lookup[labels]=np.arange(len(labels))
    target=torch.from_numpy(lookup[y[idx]])
    assert target.min()>=0 and target.bincount().eq(1000).all()
    for _ in range(12):
        for j in torch.randperm(len(idx)).split(256):
            loss=nn.functional.cross_entropy(net(images[j]),target[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return tuple(p.detach().numpy().copy() for p in net.parameters())

def forward(params,x):
    w,b,u,c,v,d=params
    a=np.maximum(0,x@w.T+b)
    h=np.maximum(0,a@u.T+c)
    return a,h,h@v.T+d

def regression(x,y):
    # Intercept is not penalised. Scale relative to average feature variance.
    x=x.astype(np.float64)
    t=x-x.mean(0)
    gram=t.T@t
    reg=.01*np.trace(gram)/len(gram)
    w=np.linalg.solve(gram+reg*np.eye(len(gram)),t.T@(y-y.mean(0)))
    return w.astype('float32'), (y.mean(0)-x.mean(0)@w).astype('float32')

def affine(f,x):
    return x@f[0]+f[1]

def branches(donor,old_a,old_h,fit,rng):
    # Only the 800 old calibration examples enter this function.
    # A branch = (hidden matrix, hidden bias, output weights, A skip, bias)
    w,b,u,c,v,d=donor
    target=v[-1]-v[:-1].mean(0)
    bias=d[-1]-d[:-1].mean()
    a,h,_=forward(donor,fit)
    truth=h@target+bias
    r,t=regression(old_a,a)
    rp,tp=regression(old_a,a[rng.permutation(len(a))])
    # Fit images are sorted into eight blocks by old class.
    order=np.concatenate([rng.permutation(100)+i*100 for i in range(8)])
    rb,tb=regression(old_a,a[order])
    U,_,Vt=np.linalg.svd((old_a-old_a.mean(0)).T@(a-a.mean(0)))
    rot=U@Vt
    bias_rot=a.mean(0)-old_a.mean(0)@rot
    zero=np.zeros(64,dtype=np.float32)
    empty=np.empty((0,96),dtype=np.float32)
    score=target*np.linalg.norm(np.c_[u,c],axis=1)
    high=np.argsort(-score)
    rand=rng.permutation(64)
    top=high[:8]
    aligned=u@r.T
    shifted=c+u@t
    def subset(ix):
        return aligned[ix], shifted[ix], target[ix], zero, bias
    out={'copy_head':(empty,c[:0],target[:0],target,bias),
         'direct':(u,c,target,zero,bias),
         'aligned':(aligned,shifted,target,zero,bias),
         'shuffled':(u@rp.T,c+u@tp,target,zero,bias),
         'within':(u@rb.T,c+u@tb,target,zero,bias),
         'rotate':(u@rot.T,c+u@bias_rot,target,zero,bias),
         'linear':(empty,c[:0],target[:0],*regression(old_h,truth))}
    for k in [2,4,8,16,32]:
        out['top'+str(k)]=subset(high[:k])
        out['random'+str(k)]=subset(rand[:k])
    for key,ix in [('hybrid',top),('random_hybrid',rand[:8])]:
        part=out['top8' if key=='hybrid' else 'random8']
        approx=eval_branch(part,old_a,old_h)
        residual,offset=regression(old_h,truth-approx)
        out[key]=(*part[:3],residual,bias+offset)
    return out, target, bias

def eval_branch(branch,a,h):
    u,c,v,residual,bias=branch
    return np.maximum(0,a@u.T+c)@v+h@residual+bias

def macro(hit,y,classes):
    return np.mean([hit[y==k].mean() for k in classes])

def evaluate(dataset,index,xy,save_examples=False):
    (x,y),(xt,yt)=xy
    seed=11700+index+(1000 if dataset=='fashion' else 0)
    rng=np.random.default_rng(seed)
    new=np.array(PAIRS[index])
    old=np.setdiff1d(np.arange(10),new)
    shared=rng.choice(old,4,replace=False)
    bag=np.stack([rng.permutation(np.flatnonzero(y==k))[:3200] for k in range(10)])
    assert np.unique(bag).size==bag.size
    fit=x[bag[old,3000:3100].ravel()]
    cal=x[bag[old,3100:3200].ravel()]
    assert not np.isin(y[bag[old].ravel()],new).any()
    A=train(seed*10,x,y,old,bag[old,:1000].ravel())
    joint=train(seed*10+3,x,y,np.arange(10),bag[:,:1000].ravel())
    donors=[]
    for i,k in enumerate(new):
        classes=np.r_[shared,k]
        donors.append(train(seed*10+1+i,x,y,classes,bag[classes,1000+i*1000:2000+i*1000].ravel()))
    nfit,ncal=len(fit),len(cal)
    n=nfit+ncal
    X=np.concatenate([fit,cal,xt])
    a,h,logits=forward(A,X)
    logits-=logits.mean(1,keepdims=True)
    old_scores=logits.max(1)
    y0=old[logits[n:].argmax(1)]
    old_ok=macro(y0==yt,yt,old)
    is_old=np.isin(yt,old)
    jointpred=forward(joint,xt)[2].argmax(1)
    info=dict(dataset=dataset,seed=seed,pair='p'+''.join(map(str,new)),
              shared='s'+''.join(map(str,shared)),old_base=old_ok,
              joint_old=macro(jointpred==yt,yt,old),joint_new=macro(jointpred==yt,yt,new))
    params=[]
    raw=[]
    for D in donors:
        parts,v,b=branches(D,a[:nfit],h[:nfit],fit,rng)
        params.append(parts)
        scores={name:eval_branch(graft,a,h) for name,graft in parts.items()}
        scores['two_donors']=forward(D,X)[1]@v+b
        raw.append(scores)
    rows=[]
    def z(values):
        return (values-values[:nfit].mean(axis=0))/np.maximum(1e-6,values[:nfit].std(axis=0))
    def record(method,adjusted):
        trial=adjusted[n:]
        win=trial.argmax(1)
        accept=trial.max(1)>0
        pred=np.where(accept,new[win],y0)
        flipped=np.where(accept,new[1-win],y0)
        assert np.array_equal((pred==yt)[is_old],(flipped==yt)[is_old])
        rows.append(dict(**info,method=method,old=macro(pred==yt,yt,old),
                         new=macro(pred==yt,yt,new),wrong_names=macro(flipped==yt,yt,new),
                         false_new=accept[is_old].mean(),binary=macro(new[win]==yt,yt,new),
                         all_classes=macro(pred==yt,yt,range(10)),
                         first=(pred[yt==new[0]]==new[0]).mean(),second=(pred[yt==new[1]]==new[1]).mean()))
        return pred
    for name in raw[0]:
        d=np.stack([s[name] for s in raw],axis=1)
        # Compare standardized evidence for a new class to A's best old logit.
        margin=z(d)-z(old_scores)[:,None]
        threshold=np.quantile(margin[nfit:n],1-FPR,axis=0)
        pred=record(name,margin-threshold)
        if save_examples and name=='hybrid':
            # Standalone network. Only A and the two small grafts are retained.
            saved={f'a{j}':p for j,p in enumerate(A)}
            for i in [0,1]:
                saved.update({f'b{i}_{j}':p for j,p in enumerate(params[i][name])})
            saved.update(old=old,new=new,mean=d[:nfit].mean(0),sd=d[:nfit].std(0),
                        old_mean=old_scores[:nfit].mean(),old_sd=old_scores[:nfit].std(),
                        threshold=threshold,test_pred=pred,original_pred=y0,test_y=yt)
            np.savez_compressed(ROOT/(dataset+'_example.npz'),**saved)
    # Diagnostic controls inspired by study 01, using an independent random stream.
    for block in (1,2):
        random=np.random.default_rng(seed+90000+block)
        noise=(random.random((n,14//block,14//block))<.30).astype('float32')
        noise=noise.repeat(block,axis=1).repeat(block,axis=2).reshape(n,-1)
        an,hn,ln=forward(A,noise)
        ln-=ln.mean(1,keepdims=True)
        noise_scores=[]
        real_scores=[]
        for D in donors:
            w,b,u,c,v,offset=D
            da=forward(D,noise[:nfit])[0]
            r,t=regression(an[:nfit],da)
            graft=(u@r.T,c+u@t,v[-1]-v[:-1].mean(0),np.zeros(64,dtype=np.float32),
                   offset[-1]-offset[:-1].mean())
            noise_scores.append(eval_branch(graft,an,hn))
            real_scores.append(eval_branch(graft,a,h))
        ds=np.stack(real_scores,1)
        margin=z(ds)-z(old_scores)[:,None]
        record('noise'+str(block),margin-np.quantile(margin[nfit:n],1-FPR,axis=0))
        synthetic_d=np.vstack([np.stack(noise_scores,1),ds[n:]])
        synthetic_old=np.r_[ln.max(1),old_scores[n:]]
        margin=z(synthetic_d)-z(synthetic_old)[:,None]
        record('no_images'+str(block),margin-np.quantile(margin[nfit:n],1-FPR,axis=0))
    # Reject low-confidence old predictions without either donor.
    prob=np.exp(logits-old_scores[:,None])
    unsure=1-1/prob.sum(1)
    choice=rng.integers(2,size=len(unsure))
    rejection=unsure-np.quantile(unsure[nfit:n],1-2*FPR)
    record('reject',np.where(np.arange(2)[None,:]==choice[:,None],rejection[:,None],-2))
    return rows

def run(datasets=('mnist','fashion'),indices=range(45),save=True):
    start=perf_counter()
    rows=[]
    with threadpool_limits(1):
        for dataset in datasets:
            xy=load(dataset)
            for i in indices:
                rows.extend(evaluate(dataset,i,xy,save_examples=(i==0 and save)))
                if i%5==4:
                    print(dataset, i+1, 'pairs, elapsed',round(perf_counter()-start,1),'s',flush=True)
    results=pd.DataFrame(rows)
    if save:
        results.to_csv(ROOT/'results.csv',index=False)
    return results

if __name__=='__main__':
    run()
