"""Fit layer-local replacements using held-out activations, without target labels."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PHASE_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import math,json,csv,collections,argparse,time
import phase
import torch as t
from torch.nn import functional as F
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=Path('../data/loop'))
parser.add_argument('--out',type=Path,default=None)
parser.add_argument('--modes',nargs='+',default=['tied','wide','multidepth'])
parser.add_argument('--seeds',type=int,nargs='+',default=list(phase.SEEDS))
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--rescore',action='store_true',help='Use saved calibration coefficients, if present')
parser.add_argument('--depths',nargs='+',type=int,default=[3,4,5])
args=parser.parse_args()
OUT=args.out or Path('cache/ring/smoke/fold' if args.smoke else 'results/ring/fold')
OUT.mkdir(exist_ok=True,parents=True)
C=phase.TARGET_SLICE
FIELDS=['acc','bpb','match','kl','prefix_mse']
t.set_grad_enabled(False)

def load_net(mode,seed):
    src=args.source/f'loop-{mode}-s{seed}'
    weights=t.load(src.with_suffix('.pt'),weights_only=True,map_location='cpu')
    blocks=6 if mode=='wide' else 1
    assert len(weights)==blocks*6+5
    def linear(z,name):return F.linear(z,weights[name+'.weight'],weights[name+'.bias'])
    def norm(z,name):return F.layer_norm(z,(64,),weights[name+'.weight'],weights[name+'.bias'])
    def active(z,k):
        prefix='blocks.'+str(k if blocks>1 else 0)
        return F.gelu(linear(norm(z,prefix+'.0'),prefix+'.1'))
    def project(g,k):
        prefix='blocks.'+str(k if blocks>1 else 0)
        return linear(g,prefix+'.3')
    def matrix(k):
        prefix='blocks.'+str(k if blocks>1 else 0)+'.3'
        return weights[prefix+'.weight'].T,weights[prefix+'.bias']
    def normout(u):return norm(u,'norm')
    def head(q):return linear(q,'head')
    embed=lambda x:F.embedding(x,weights['embed.weight'])
    return embed,active,project,matrix,normout,head,weights

def channels(x,idx):
    # For every target i on the held-out range, all features of each
    # prefix-side token are available for predicting its retained half.
    k=1<<idx
    return (x[:,127:383].flatten(0,1),x[:,128+k:384+k].flatten(0,1))

def join(pair):
    return t.cat([pair[0][:,:32],pair[1][:,32:]],-1)

def forward(net,x,depth):
    embed,active,project,matrix,norm,head,weights=net
    h=embed(x)
    for k in range(5):
        a,b=h.chunk(2,-1)
        z=t.cat([a,b.roll(1<<k,1)],-1)
        g=active(z,k)
        f=project(g,k)
        h=z+f
        if k+1==depth:
            p=join(channels(h,depth))
            zpair=channels(z,depth)
            state=channels(h,depth)
            nonlin=channels(g,depth)
            step=join(channels(f,depth))
            local=h
            for j in range(depth,5):local=local+project(active(local,j),j)
            p_local=join(channels(local,depth))
    target=join(channels(h,5))
    g_raw=active(p,5)
    u=p+project(g_raw,5)
    u_target=target+project(active(target,5),5)
    return dict(p=p,z0=zpair[0],z1=zpair[1],s0=state[0],s1=state[1],g0=nonlin[0],g1=nonlin[1],delta=step,
                teacher=target,local=p_local,g_raw=g_raw,u=u,norm=norm(u),u_target=u_target,norm_target=norm(u_target))

def materialize(net,x,depth):
    features=collections.defaultdict(list)
    for chunk in x.long().split(8):
        item=forward(net,chunk,depth)
        for k,v in item.items():
            if k not in ('z0','z1','local'):features[k].append(v.contiguous())
    return {k:t.cat(v) for k,v in features.items()}

def solve(x,y):
    # Average singular energy sets the same regularization scale across features.
    x=x.to(t.float64);y=y.to(t.float64)
    xbar=x.mean(0);ybar=y.mean(0)
    x=x-xbar;y=y-ybar
    gram=x.T@x
    ridge=1e-3*gram.diag().mean()
    a=t.linalg.solve(gram+ridge*t.eye(len(gram),dtype=t.float64),x.T@y)
    return a.float(),(ybar-xbar@a).float()

def app(features,fit):
    a,b=fit
    return features@a+b

def fit(net,dev,depth,all_methods=True):
    data=materialize(net,dev,depth)
    target=data['teacher']-data['p']
    generator=t.Generator().manual_seed(59481)
    permutation=t.randperm(len(target),generator=generator)
    settings={'teacher':None,'raw':None,'local':None}
    def group(which,ix=slice(None)):
        blocks=[]
        for j,y in enumerate(target.chunk(2,dim=-1)):
            obs=[data[f'{k}{j}'][ix] for k in which]
            blocks.append(solve(t.cat(obs,-1) if len(obs)>1 else obs[0],y[ix]))
        return t.cat([a for a,b in blocks],1),t.cat([b for a,b in blocks],0)
    settings['fold']=group('g')
    settings['readout']=solve(data['norm'],data['norm_target'])
    if all_methods:
        settings['fold256']=group('g',permutation[:256])
        settings['fold4096']=group('g',permutation[:4096])
        settings['bias']=target.mean(0)
        settings['triple']=None
        u=data['delta']
        settings['scalar']=t.sum(target*u)/u.square().sum()
        a=u-u.mean(0)
        alpha=((target-target.mean(0))*a).sum(0)/a.square().sum(0).clamp_min(1e-8)
        settings['channel']=(alpha,target.mean(0)-alpha*u.mean(0))
        settings['side']=group('s')
        settings['pair']=solve(data['p'],target)
        settings['joint']=group('gs')
        settings['fusion']=solve(data['g_raw'],data['u_target']-data['u'])
    return settings

def predict(net,item,settings,depth,check):
    embed,active,project,matrix,norm,head,weights=net
    p=item['p']
    base=item['teacher']
    direct=0.
    for name,value in settings.items():
        p1=p
        final=None
        if name=='teacher':p1=base
        elif name=='raw':pass
        elif name=='local':p1=item['local']
        elif name=='bias':p1=p+value
        elif name=='triple':p1=p+2*item['delta']
        elif name=='scalar':p1=p+value*item['delta']
        elif name=='channel':p1=p+value[0]*item['delta']+value[1]
        elif name=='pair':p1=p+app(p,value)
        elif name=='fusion':
            mat,bias=matrix(5)
            final=norm(p+app(item['g_raw'],(mat+value[0],bias+value[1])))
        elif name=='readout':final=app(item['norm'],value)
        elif name.startswith('fold'):
            mat,bias=matrix(depth-1)
            w=mat+value[0];b=bias+value[1]
            # Actually use one combined projection when computing the adapted prefix.
            p1=join([item[f'z{j}']+app(item[f'g{j}'],(w,b)) for j in range(2)])
            if check:
                corrected=p+join([app(item[f'g{j}'],value) for j in range(2)])
                direct=max(direct,float((corrected-p1).abs().max()))
        elif name in ('side','joint'):
            which='gs' if name=='joint' else 's'
            p1=p+join([app(t.cat([item[f'{k}{j}'] for k in which],1),value) for j in range(2)])
        else:raise KeyError(name)
        if final is None:final=norm(p1+project(active(p1,5),5))
        yield name,head(final),((base-p1)**2).mean(-1),direct

def witness(net,settings,depth,x):
    # Independently run the shortened model with the changed projection in its
    # original location. Check own-label invariance and two equivalent formulas.
    embed,active,project,matrix,norm,head,weights=net
    w,b=matrix(depth-1)
    w=w+settings['fold'][0];b=b+settings['fold'][1]
    def shortened(token):
        h=embed(token)
        for k in range(depth):
            left,right=h.chunk(2,-1)
            z=t.cat([left,right.roll(1<<k,1)],-1)
            g=active(z,k)
            h=z+(project(g,k) if k<depth-1 else F.linear(g,w.T,b))
        p=join(channels(h,depth))
        return head(norm(p+project(active(p,5),5))).reshape(len(token),256,-1)
    y=shortened(x);changed=x.clone()
    i=t.arange(len(x));pos=(i*127)%256
    changed[i,pos+128]=(changed[i,pos+128]+113)%256
    assert t.equal(y[i,pos],shortened(changed)[i,pos])
    item=forward(net,x,depth)
    k,logits,_,delta=next(predict(net,item,{'fold':settings['fold']},depth,True))
    delta=max(delta,float((y-logits.reshape_as(y)).abs().max()))
    assert delta<1e-4,delta
    return delta

def score(net,settings,x,depth):
    measurements=collections.defaultdict(list)
    rounded=collections.defaultdict(int)
    for chunk in x.long().split(8):
        item=forward(net,chunk,depth)
        y=chunk[:,C].reshape(-1)
        for name,logits,mse,err in predict(net,item,settings,depth,False):
            dist=logits.log_softmax(-1)
            pred=logits.argmax(-1)
            if name in ('teacher','raw','local'):
                rounded[name]+=int((pred!=dist.argmax(-1)).sum())
            if name=='teacher':ref=dist;teacher=ref.exp();best=pred
            bits=F.nll_loss(dist,y,reduction='none')/math.log(2)
            kl=((ref-dist)*teacher).sum(-1)/math.log(2)
            vals=[(pred==y).float(),bits,(pred==best).float(),kl,mse]
            v=t.stack([a.reshape(len(chunk),256).mean(1) for a in vals],1)
            measurements[name].append(v.numpy())
    return {k:np.concatenate(v) for k,v in measurements.items()},dict(rounded)

def run(mode,seed,depth,dev,tests):
    key=f'fold-{mode}-s{seed}-d{depth+1}'
    report=OUT/(key+'.json')
    if report.exists() and report.with_suffix('.npz').exists():
        old=json.loads(report.read_text())
        if old.get('argmax')=='logits' and old['smoke']==args.smoke:return
    start=time.monotonic()
    net=load_net(mode,seed)
    summary=dict(mode=mode,seed=seed,depth=depth+1,dev_sha=phase.arrayhash(dev),evalsha={},fields=FIELDS,
                 dev_n=256*len(dev),worst=0.,reference_error=0.,smoke=args.smoke,argmax='logits',rounding={})
    path=report.with_suffix('.pt')
    if args.rescore and path.exists():
        settings=t.load(path,map_location='cpu',weights_only=True)
    else:
        settings=fit(net,dev,depth,all_methods=(mode=='tied' and depth==3))
        t.save(settings,path)
    summary['methods']=list(settings)
    previous=args.source/f'loop-{mode}-s{seed}.json'
    prev=json.loads(previous.read_text())
    with np.load(previous.with_suffix('.npz')) as file:base=dict(file)
    raw={}
    for split,(x,g) in tests.items():
        sha=phase.arrayhash(x)
        assert prev['eval'][split]['sha']==sha
        assert np.array_equal(g,base[split+'_docs'])
        summary['evalsha'][split]=sha
        x=x[:8] if args.smoke else x
        delta=witness(net,settings,depth,x[:4].long())
        summary['worst']=max(summary['worst'],delta)
        per,rounded=score(net,settings,x,depth)
        summary['rounding'][split]=rounded
        raw[split+'_docs']=g[:len(x)]
        for label,y in per.items():
            assert y.shape==(len(x),len(FIELDS)) and np.isfinite(y).all()
            raw[split+'_'+label]=y
            align={'teacher':'r32','raw':f'r{1<<depth}','local':f'r{1<<depth}_d6'}
            if label in align and align[label] in prev['heads']:
                prior=base[split][:len(x),prev['heads'].index(align[label]),:2]
                error=np.max(np.abs(prior-y[:,:2]))
                if error>=1e-4:
                    mismatch=np.flatnonzero(prior[:,0]!=y[:,0])
                    print('mismatch',key,split,label,'windows',mismatch[:20].tolist(),
                          'absolute loss difference',float(np.max(np.abs(prior[:,1]-y[:,1]))),flush=True)
                summary['reference_error']=max(summary['reference_error'],float(error))
        print(key,split,'elapsed',round(time.monotonic()-start,1),
              ' '.join(f'{name}={100*y[:,0].mean():.3f}' for name,y in per.items()),flush=True)
    assert summary['reference_error']<1e-4,summary
    summary['elapsed']=time.monotonic()-start
    np.savez_compressed(report.with_suffix('.npz'),**raw)
    report.write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    assert not phase.SMOKE,'Use the --smoke flag here instead of setting SMOKE'
    train,dev,tests=phase.corpora()
    del train
    if args.smoke:dev=dev[:10]
    print('dev',len(dev),phase.arrayhash(dev),flush=True)
    for mode in args.modes:
        for depth in ((4,3,2) if mode=='tied' else (3,)):
            if depth+1 not in args.depths:continue
            for seed in args.seeds:
                run(mode,seed,depth,dev,tests)
