"""Frozen-feature coordinate transfer via paired synthetic inputs and filter interventions."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,time,argparse,csv,json,resource,copy
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch as t
from internal import (CNN,mid,image_file,patches,elapsed,norm,template,moments,precision,swaps,
                      suffix_scores,solve,align,predict,make_address,programs,index,symmetries,
                      OUT,BUDGET,SEEDS,CUTS,SMOKEDIR,digest)
from spatial import cifar100
t.set_num_threads(1)
ALPHAS=(0.,.5,1.,1.5,2.)
COLORS=(0.,.85,1.)
PREFIX=(1,4,16,64,256,1024,4096)
FIELD_SEED=74027
PRIMARY='a1.0-c85'
CONTROL='a0.0-c85'

def tag(a,c):return f'a{a:.1f}-c{round(100*c)}'
def stats(net,raw):
    x=raw
    for i,cut in enumerate(CUTS):
        groups=[]
        for block in x.split(160):
            v=block
            if cut==4:
                v=(v.float()/127.5-1. if v.dtype==t.uint8 else v)
                v=v.reshape(len(v),16,16,-1).permute(0,3,1,2)
            groups.append(net.layers[cut-4:cut](v))
        x=t.cat(groups)
        yield cut,x.permute(0,2,3,1).reshape(len(x),-1,x.shape[1]).contiguous().numpy()
def fields(count,alpha,color):
    rng=np.random.default_rng(FIELD_SEED)
    f=np.fft.fftfreq(32)
    rad=np.sqrt(f[:,None]**2+f[None,:]**2);rad[0,0]=1
    amp=rad**(-alpha);amp[0,0]=0
    amp=(amp/np.sqrt((amp**2).mean())).astype('float32')
    groups=[]
    for i in range(0,count,128):
        z=rng.standard_normal((min(count-i,128),32,32,4),dtype='float32')
        y=np.fft.ifft2(np.fft.fft2(z,axes=(1,2))*amp[None,:,:,None],axes=(1,2)).real
        x=np.float32(.45)*(np.float32(color**.5)*y[:,:,:,:1]+np.float32((1-color)**.5)*y[:,:,:,1:])
        groups.append(x.clip(-1,1).astype('float32'))
    y=np.concatenate(groups)
    return t.from_numpy(y.reshape(count,16,2,16,2,3).transpose(0,1,3,2,4,5).reshape(count,256,12))
def reflected(net):
    alt=copy.deepcopy(net)
    for idx in (0,4):
        k=net.layers[idx].weight
        kw=k.flip(-1)
        if idx==0:kw=kw.reshape(len(k),2,2,3,3,3).flip(2).reshape(k.shape)
        alt.layers[idx].weight.copy_(kw)
    return alt.eval()
def reflected_input(x):return x.reshape(len(x),16,16,2,2,3).flip(2,4).reshape(x.shape)
def filter_map(z,standard=True):
    x=norm(z[None])[0] if standard else z
    A=template(x) if len(x)%32==0 else moments(x[None])[0]
    return precision(A,False)
def build_bank(nets,refs,dest):
    count=len(refs);bank={(s,cut):{} for s in SEEDS for cut in CUTS}
    profile=[];reflection=[]
    def record(seed,cut,key,source,tic):
        profile.append(dict(seed=seed,cut=cut,method=key,step=source,cpu_ms=elapsed(tic)))
    t.manual_seed(173021)
    initial=CNN(12,10,False).eval()
    modes=[(tag(a,c),a,c) for a in ALPHAS for c in COLORS]+[('real',None,None)]
    for key,a,c in modes:
        tick=time.process_time_ns()
        raw=refs if a is None else fields(count,a,c)
        record(0,0,key,'create',tick)
        for s,network in nets.items():
            tic=time.process_time_ns()
            values=dict(stats(network,raw))
            record(s,8,key,'two_cuts',tic)
            if key==PRIMARY:
                measured=dict(stats(reflected(network),reflected_input(raw)))
                random=dict(stats(initial,raw))
            for cut,x in values.items():
                target=bank[(s,cut)]
                tic=time.process_time_ns();target[key]=filter_map(x);record(s,cut,key,'template',tic)
                if key in (PRIMARY,'real'):target[key+'-raw']=filter_map(x,False)
                if key!=PRIMARY:continue
                for n in PREFIX:
                    if n>=count:continue
                    tic=time.process_time_ns();target[f'n{n}']=filter_map(x[:n]);record(s,cut,f'n{n}','template',tic)
                w=math.isqrt(x.shape[1]);C=x.shape[2];W=target[key]
                expected=x.reshape(count,w,w,C)[:,:,::-1].reshape(x.shape)
                err=float(np.abs(expected-measured[cut]).max())
                assert err<1.e-4,(s,cut,err)
                target['reflect']=filter_map(measured[cut])
                symbolic=W.copy();m=len(W)//2
                symbolic[:m]=swaps(symbolic[:m])
                target['reflect-exact']=symbolic
                deviation=float(np.max(abs(target['reflect']-symbolic))/np.max(abs(symbolic)))
                assert deviation<1.e-3,(s,cut,deviation)
                reflection.append(dict(seed=s,cut=cut,activation_max_abs=err,precision_rel_linf=deviation))
                rho=np.random.default_rng(9987+cut).permutation(C)
                ids=np.r_[rho,rho+C,2*C]
                target['channels']=W[:,ids][:,:,ids]
                target['init']=filter_map(random[cut])
            del values
            if key==PRIMARY:del measured,random
        print('template',key,'max KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    for seed,other in (SEEDS,SEEDS[::-1]):
        for cut in CUTS:bank[(seed,cut)]['other']=bank[(other,cut)][PRIMARY]
    for name,rows in [('noise_setup.csv',profile),('noise_reflect.csv',reflection)]:
        with (dest/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for (s,cut),kernels in bank.items():np.savez_compressed(dest/f'noise-prior-{s}-{cut}.npz',**kernels)
    return bank

def routes(cal,bank,charge):
    b=len(cal);groups={}
    for use_std in (True,False):
        names=[a for a in bank if a.endswith('-raw')!=use_std]
        tic=time.process_time_ns()
        raw=norm(cal) if use_std else cal
        Y=moments(raw)
        charge('moments-std' if use_std else 'moments-raw',tic)
        tic=time.process_time_ns()
        prior=np.stack([bank[a] for a in names])
        L=Y.shape[1]
        weights=np.stack([prior,swaps(prior)]).reshape(2*len(names)*L,-1)
        values=Y.reshape(b*L,-1)
        scores=(weights@values.T).reshape(2,len(names),L,b,L).transpose(0,3,1,2,4)
        same,back=scores
        cost=np.minimum(same,back)
        order=np.stack([linear_sum_assignment(c)[1] for c in cost.reshape(-1,L,L)]).reshape(b,len(names),L)
        signs=np.take_along_axis(same>back,order[...,None],3)[...,0].astype(int)
        idx=make_address(order,signs)
        for i,k in enumerate(names):groups[k]=idx[:,i]
        charge('match-std' if use_std else 'match-raw',tic)
    return groups
def evaluate(net,seed,cut,task,signal,labels,rows,bank,dest,model_hash,smoke):
    n=len(rows);L=signal.shape[-2].bit_length()-1
    draw=np.random.default_rng((78091 if task=='cifar' else 193028)+cut)
    permutations=np.stack([draw.permutation(L) for _ in range(n)])
    sign=draw.integers(2,size=(n,L))
    shifted=np.stack([index(p,c) for p,c in zip(permutations,sign)])
    d4=symmetries(L//2)
    if smoke:rowids=np.arange(n*17).reshape(n,17)
    else:rowids=rows
    for k in BUDGET:
        answers=[];all_choices=[];clean=[];cost={}
        out=dest/f'noise-{task}-{seed}-{cut}-{k}.npz'
        if out.exists() and not smoke:continue
        timer=time.monotonic()
        def charge(name,tic):cost[name]=cost.get(name,0.)+elapsed(tic)
        for start in range(0,n,16):
            sl=slice(start,start+16)
            ids=rowids[sl];b=len(ids)
            cal=align(signal[ids[:,:k]],shifted[sl])
            inferred=routes(cal,bank,charge)
            inferred['unadjusted']=np.broadcast_to(np.arange(1<<L),(b,1<<L))
            if k==4:
                tic=time.process_time_ns()
                base,_=solve(cal);charge('geometry',tic)
                inferred['dp']=base
                candidates=base[:,d4]
                sc=suffix_scores(net,cut,cal,candidates,charge)
                for name,val in sc.items():inferred['dp-'+name]=candidates[np.arange(b),val.argmin(1)]
            # Every alignment method has returned before the 17th image is fetched.
            fresh=signal[ids[:,16]]
            tic=time.process_time_ns()
            ref=predict(net,cut,fresh);charge('clean-suffix',tic)
            new=align(fresh,shifted[sl])
            names=list(inferred)
            grid=np.stack([inferred[h] for h in names],1)
            order,dirs=programs(grid)
            assert np.array_equal(make_address(order,dirs),grid)
            all_choices.append(np.concatenate([order,dirs],2).astype('int8'))
            # Share identical routes within an example to limit CPU. Each prediction uses only that query.
            u=np.repeat(np.arange(b),len(names))
            z=np.column_stack([u,grid.reshape(len(u),-1)])
            distinct,back=np.unique(z,axis=0,return_inverse=True)
            tic=time.process_time_ns()
            query=new[distinct[:,0,None],distinct[:,1:]]
            reply=predict(net,cut,query);charge('distinct-suffix',tic)
            cost['distinct-query-count']=cost.get('distinct-query-count',0.)+len(distinct)
            answers.append(reply[back.reshape(b,len(names))]);clean.append(ref)
        prog=np.concatenate(all_choices);a=np.concatenate(answers);p=np.concatenate(clean)
        assert np.isfinite(a).all() and np.isfinite(p).all()
        if task=='cifar' and not smoke:
            with np.load(OUT/f'internal-{seed}-{cut}-{k}.npz') as prev:
                assert np.array_equal(prev['rows'],rows) and np.array_equal(prev['permutations'],permutations)
                assert np.array_equal(prev['signs'],sign) and np.allclose(p,prev['original'],atol=2.e-5)
                for current,former in [('real','real-std'),('real-raw','real'),('unadjusted','unadjusted')]:
                    i=names.index(current);j=prev['methods'].tolist().index(former)
                    assert np.array_equal(make_address(prog[:,i,:L].astype(int),prog[:,i,L:].astype(int)),prev['routes'][:,j])
                    assert np.allclose(a[:,i],prev['answers'][:,j],atol=2.e-5)
        np.savez_compressed(out,methods=names,rows=rows,permutations=permutations,signs=sign,program=prog,
                            original=p,answers=a,labels=(labels[rows[:,16]] if labels is not None else np.empty(0)),
                            cost_names=list(cost),cost_ms=list(cost.values()),model_hash=model_hash)
        print('saved',task,seed,cut,k,len(names),'methods',round(time.monotonic()-timer,2),'seconds',
              'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

@t.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--source',default=Path('../data/classify'),type=Path)
    p.add_argument('--tasks',nargs='+',default=['cifar100','cifar'])
    p.add_argument('--skip-templates',action='store_true')
    args=p.parse_args()
    dest=SMOKEDIR if args.smoke else OUT
    models={};hashes={}
    for seed in SEEDS:
        file=args.source/f'tree-cifar-{seed}.pt'
        hashes[seed]=digest(file)
        m=CNN(12,10,False)
        m.load_state_dict(t.load(file,weights_only=True,map_location='cpu')['cnn']);models[seed]=m.eval()
    if args.skip_templates:
        bank={}
        for s in SEEDS:
            for cut in CUTS:
                with np.load(dest/f'noise-prior-{s}-{cut}.npz') as raw:bank[(s,cut)]={k:raw[k] for k in raw.files}
    else:
        pool=image_file('cifar','train')[0]
        split=np.random.default_rng(6145).permutation(len(pool))[2048:]
        keep=split[np.random.default_rng(1147).permutation(len(split))[:4096]]
        ref=patches(pool[keep[:128] if args.smoke else keep]);del pool
        bank=build_bank(models,ref,dest);del ref
    for task in args.tasks:
        if task=='cifar100':
            x=t.from_numpy(cifar100());labels=None
        elif task=='cifar':
            raw,labels=image_file(task,'test')
            x=patches(raw);del raw
        else:raise KeyError(task)
        with np.load(OUT/f'spatial-{task}-pixel.npz') as prev:rows=prev['rows']
        assert np.unique(rows).size==rows.size and rows.shape==(588,17)
        if args.smoke:rows=rows[:5];x=x.index_select(0,t.from_numpy(rows.reshape(-1)))
        for s,net in models.items():
            for cut,y in stats(net,x):
                evaluate(net,s,cut,task,y,labels,rows,bank[(s,cut)],dest,hashes[s],args.smoke)
        del x
if __name__=='__main__':run()
