"""Frozen CNN tensor layout transfer at two intermediate features on disjoint CIFAR examples."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
import math,json,sys,time,argparse,hashlib,resource
from pathlib import Path
import numpy as np
import torch as t
from run import patches,features,image_file,CNN
from photo import index,inverse,orient,swaps,profile,means,squared
from directed import precision,blocks
from arrange import make_address,programs,selected_cost,likelihood
from spatial import OUT,symmetries
from float_grid import solve,energy
t.set_num_threads(1)
BUDGET=(1,4,16)
SOURCES=('white','pink','real')
SEEDS=(173,821)
CUTS=(4,8)
SMOKEDIR=Path('cache/classify-smoke')

def noise(kind,count):
    rng=np.random.default_rng(108535)
    if kind=='white':
        z=rng.standard_normal((count,32,32,3),dtype='float32')
    elif kind=='pink':
        p=np.fft.fftfreq(32)
        h=(p[:,None]**2+p[None,:]**2)**.5;h[0,0]=1
        filt=1/h;filt[0,0]=0
        filt=(filt/(filt**2).mean()**.5).astype('float32')
        groups=[]
        for i in range(0,count,128):
            a=rng.standard_normal((min(count-i,128),32,32,4),dtype='float32')
            a=np.fft.ifft2(np.fft.fft2(a,axes=(1,2))*filt[None,:,:,None],axes=(1,2)).real
            groups.append(np.float32(.85**.5)*a[:,:,:,:1]+np.float32(.15**.5)*a[:,:,:,1:])
        z=np.concatenate(groups)
    else:raise KeyError(kind)
    z=(.45*z).clip(-1,1).astype('float32')
    return t.from_numpy(z.reshape(count,16,2,16,2,3).transpose(0,1,3,2,4,5).reshape(count,256,12))
def elapsed(tic):return (time.process_time_ns()-tic)/1.e6
def mid(network,cut,p):
    prefix=network.layers[:cut]
    outputs=[]
    for block in p.split(128):
        r=features(block).reshape(len(block),16,16,-1).permute(0,3,1,2)
        y=prefix(r)
        outputs.append(y.permute(0,2,3,1).reshape(len(block),-1,y.shape[1]).contiguous())
    return t.cat(outputs,0).numpy()
def reshape(x):
    w=math.isqrt(x.shape[-2]);assert x.shape[-2]==w*w
    return t.from_numpy(x).reshape(-1,w,w,x.shape[-1]).permute(0,3,1,2)
def align(x,idx):
    # x [B,K,N,C] or [B,N,C], idx [B,N] or [B,8,N] for evaluating all symmetries.
    xshape=x.shape;more=idx.ndim-2
    if more:x=x[:,None]
    return np.take_along_axis(x,idx[...,None,:,None] if len(xshape)==4 else idx[...,None],axis=-2)
def norm(x):
    m=x.mean((1,2),keepdims=True)
    s=np.sqrt(x.var((1,2),keepdims=True)+1.e-6)
    return (x-m)/s
def moments(x):
    b,k,n,c=x.shape
    L=n.bit_length()-1
    out=np.ones((b,L,c*2+1,c*2+1),dtype=np.float64)
    for j in range(L):
        y=blocks(x.reshape(b*k,n,c),j).reshape(b,k*(n//2),2*c).astype(float)
        mean=y.mean(1)
        out[:,j,:-1,:-1]=(y.transpose(0,2,1)@y)/y.shape[1]
        out[:,j,-1,:-1]=mean;out[:,j,:-1,-1]=mean
    return out
def template(x):
    assert len(x)%32==0
    return np.concatenate([moments(a.reshape(1,*a.shape)) for a in np.split(x,len(x)//32)]).mean(0)
def refset(network,cut,refs,count):
    priors={};setup={}
    for source in SOURCES:
        tick=time.process_time_ns()
        x=mid(network,cut,refs if source=='real' else noise(source,count))
        setup[source+'_features']=elapsed(tick)
        tick=time.process_time_ns()
        Z=template(x);priors[source]=(Z,precision(Z,False))
        setup[source+'_prepare']=elapsed(tick)
        tick=time.process_time_ns()
        Z=template(norm(x[None])[0]);priors[source+'-std']=(Z,precision(Z,False))
        setup[source+'_std_prepare']=elapsed(tick)
        if source=='real':basis=(x.mean(0),x.var(0)+.01)
    return priors,basis,setup

def estimate_pairs(cal,candidates,priors,basis,charge):
    b=len(cal);row=np.arange(b)
    def both(key,C1,C2):
        got[key]=np.stack([inverse(*orient(a,r)) for a,r in zip(C1,C2)])
        losses=selected_cost(C1,C2,order,s)
        got['dp-'+key]=candidates[row,losses.argmin(1)]
    order,s=programs(candidates)
    got={}
    for use_std in (False,True):
        tic=time.process_time_ns()
        y=moments(norm(cal) if use_std else cal);flip=swaps(y)
        charge('moments-std' if use_std else 'moments',tic)
        for key,(basis_m,K) in priors.items():
            if key.endswith('-std')!=use_std:continue
            tic=time.process_time_ns()
            q=np.stack([y,flip]).reshape(2*b,y.shape[1],-1)
            scores=K.reshape(len(K),-1)@q.transpose(0,2,1)
            both(key,scores[:b],scores[b:]);charge(key,tic)
            if key=='real':
                tic=time.process_time_ns()
                f1,r1=[squared(means(basis_m),means(j)) for j in (y,flip)]
                c=squared(profile(basis_m),profile(y))
                both('profile',c+(f1>r1)*1.,c+(f1<=r1)*1.)
                charge('profile',tic)
    tic=time.process_time_ns()
    s=likelihood((cal.mean(1),(cal*cal).mean(1)),basis,candidates)
    got['dp-position']=candidates[row,s.argmin(1)];charge('position',tic)
    return got
def entropy(p):return -(p*p.clamp_min(1.e-30).log()).sum(-1)
def bn_score(state,bn,b,k):
    q=state.reshape(b,8,k,*state.shape[1:])
    # FP32 spatial moments aggregated over all k calibration items.
    m=q.mean((2,4,5));v=(q*q).mean((2,4,5))-m*m
    r=(v.clip(min=0)+bn.eps)/(bn.running_var+bn.eps)
    cost=(m-bn.running_mean)**2/(bn.running_var+bn.eps)+r-1-r.log()
    return .5*cost.mean(-1)
def suffix_scores(network,cut,cal,candidates,charge):
    b,k=cal.shape[:2]
    tic=time.process_time_ns()
    state=reshape(align(cal,candidates))
    charge('gather8',tic)
    scores=[];layers=network.layers
    start=time.process_time_ns()
    for i in range(cut,len(layers),4):
        state=layers[i](state);bn=layers[i+1]
        scores.append(bn_score(state,bn,b,k))
        if i==cut:charge('bn-next',start)
        state=layers[i+3](layers[i+2](bn(state)))
    p=network.head(state).softmax(-1).reshape(b,8,k,-1)
    h=entropy(p).mean(2);info=entropy(p.mean(2))-h
    charge('bn-full+entropy',start)
    return dict(next=scores[0].numpy(),all=t.stack(scores).sum(0).numpy(),
                entropy=h.numpy(),info=-info.numpy())
def predict(network,cut,x):
    layers=network.layers[cut:]
    return network.head(layers(reshape(x))).softmax(-1).numpy().reshape(*x.shape[:-2],-1)
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()

def one(net,cut,seed,refs,tests,labels,rows,src,dest,smoke):
    ctest=tests.index_select(0,t.from_numpy(rows.flatten())) if smoke else tests
    tic=time.process_time_ns()
    signals=mid(net,cut,ctest)
    print('map',seed,cut,signals.shape,round(elapsed(tic)),flush=True)
    n=signals.shape[1];L=n.bit_length()-1
    rng=np.random.default_rng(78091+cut);G=len(rows)
    pi=np.stack([rng.permutation(L) for _ in range(G)])
    sign=rng.integers(2,size=(G,L))
    observed=np.stack([index(a,s) for a,s in zip(pi,sign)])
    d4=symmetries(L//2)
    priors,basis,setup=refset(net,cut,refs,len(refs))
    file=src/f'tree-cifar-{seed}'
    if not smoke:
        with np.load(file.with_suffix('.npz')) as z:
            assert np.array_equal(labels,z['labels'])
            previous=z['pred_cnn'][rows[:,16]]
    # All per-group outputs, prediction labels and costs. Preserve calibration orientations for replay.
    for k in BUDGET:
        output={};times={};all_scores={};stage=time.monotonic()
        def charge(name,tic):times[name]=times.get(name,0.)+elapsed(tic)
        def add(name,value):output.setdefault(name,[]).append(value)
        for a in range(0,G,12):
            sl=slice(a,min(a+12,G))
            rowids=rows[sl]
            if smoke:rowids=np.arange(G*17).reshape(G,17)[sl]
            sh=observed[sl];b=len(sh)
            cal=align(signals[rowids[:,:k]],sh)
            tic=time.process_time_ns()
            base,loss=solve(cal)
            candidates=base[:,d4];charge('dp',tic)
            assert np.allclose(loss,energy(cal,base),rtol=1.e-8)
            # No access to labels or query features inside either of these functions.
            zero=np.broadcast_to(np.arange(n),(b,n))
            routes=dict(unadjusted=zero,dp=base)
            scores=suffix_scores(net,cut,cal,candidates,charge)
            for tag,val in scores.items():
                assert np.all(np.isfinite(val))
                routes['dp-'+tag]=candidates[np.arange(b),val.argmin(1)]
                all_scores.setdefault(tag,[]).append(val)
            routes.update(estimate_pairs(cal,candidates,priors,basis,charge))
            # The 17th image is used only after the adaptation step.
            clean=signals[rowids[:,16]]
            tic=time.process_time_ns()
            p0=predict(net,cut,clean);charge('clean-suffix',tic)
            query=align(clean,sh)
            tic=time.process_time_ns()
            d4p=predict(net,cut,align(query,candidates))
            charge('8-suffix',tic)
            names=list(routes)
            book=np.stack([routes[m] for m in names],1)
            ords,sgn=programs(book)
            assert np.array_equal(make_address(ords,sgn),book)
            tic=time.process_time_ns()
            target=align(query,book);charge('batch-gather',tic)
            tic=time.process_time_ns()
            pred=predict(net,cut,target);charge('batch-suffix',tic)
            for key,score in scores.items():
                assert np.allclose(pred[:,names.index('dp-'+key)],d4p[np.arange(b),score.argmin(1)],atol=2.e-5)
            add('routes',book.astype('int16'));add('score',loss)
            add('answers',pred);add('original',p0);add('alternatives',d4p)
        data={j:np.concatenate(seq) for j,seq in output.items()}
        more={'score_'+j:np.concatenate(seq) for j,seq in all_scores.items()}
        if not smoke:
            bad=data['original'].argmax(-1)!=previous
            if np.any(bad):
                vals=np.sort(data['original'][bad],1)
                assert np.max(vals[:,-1]-vals[:,-2])<1.e-4
        np.savez_compressed(dest/f'internal-{seed}-{cut}-{k}.npz',**data,**more,methods=names,rows=rows,labels=labels[rows[:,16]],
                            permutations=pi,signs=sign,setup_names=list(setup),setup_ms=list(setup.values()),
                            time_names=list(times),cpu_ms=list(times.values()),model_hash=digest(file.with_suffix('.pt')))
        print('saved',seed,cut,k,len(names),'methods',round(time.monotonic()-stage,2),"seconds, RSS KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

@t.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--source',default=Path('../data/classify'),type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--cuts',type=int,nargs='+',default=list(CUTS))
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    src=args.source;dest=OUT
    if args.smoke:src=dest=SMOKEDIR;args.seeds=[173]
    pool=image_file('cifar','train')[0]
    split=np.random.default_rng(6145).permutation(len(pool))[2048:]
    keep=split[np.random.default_rng(1147).permutation(len(split))[:4096]]
    refs=patches(pool[keep[:128] if args.smoke else keep]);del pool
    x,y=image_file('cifar','test');test=patches(x);del x
    with np.load(OUT/'spatial-cifar-pixel.npz') as prev:rows=prev['rows']
    assert rows.shape==(588,17) and np.unique(rows).size==rows.size
    if args.smoke:rows=rows[:5]
    for seed in args.seeds:
        net=CNN(12,10,False)
        file=src/f'tree-cifar-{seed}'
        assert bool(json.loads(file.with_suffix('.json').read_text())['smoke'])==args.smoke
        net.load_state_dict(t.load(file.with_suffix('.pt'),weights_only=True,map_location='cpu')['cnn']);net.eval()
        for cut in args.cuts:
            assert cut in CUTS
            if not args.smoke and all((dest/f'internal-{seed}-{cut}-{k}.npz').exists() for k in BUDGET):continue
            one(net,cut,seed,refs,test,y,rows,src,dest,args.smoke)
if __name__=='__main__':run()
