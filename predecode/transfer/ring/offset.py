"""One fixed correction on either side of the learned recurrence depth."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PHASE_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import math,json,csv,collections,argparse,time
import phase,fp_check
import torch as t
from torch.nn import functional as F
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=Path('../data/loop'))
parser.add_argument('--out',type=Path,default=None)
parser.add_argument('--modes',nargs='+',default=['tied','multidepth'])
parser.add_argument('--seeds',type=int,nargs='+',default=list(phase.SEEDS))
parser.add_argument('--smoke',action='store_true')
args=parser.parse_args()
OUT=args.out or Path('cache/ring/smoke/offset' if args.smoke else 'results/ring/offset')
OUT.mkdir(exist_ok=True,parents=True)
C=phase.TARGET_SLICE
FIELDS=['acc','bpb']
t.set_grad_enabled(False)

def load_net(mode,seed):
    src=args.source/f'loop-{mode}-s{seed}'
    weights=t.load(src.with_suffix('.pt'),weights_only=True,map_location='cpu')
    model=phase.Net('old6')
    model.load_state_dict(weights)
    model.eval()
    return model

def prefixes(net,x,depths):
    h=net.embed(x)
    out={}
    for k in range(1,8):
        a,b=h.chunk(2,-1)
        z=t.cat([a,b.roll(1<<(k-1),1)],-1)
        h=z+net.blocks[0](z)
        if k+1 in depths:
            left,right=h.chunk(2,-1)
            r=1<<k
            out[k+1]=t.cat([left[:,127:383],right[:,128+r:384+r]],-1)
    return out

def constants(net,low,high,depths,average_first=False,zero=False):
    h=net.embed.weight[low:high]
    if average_first:h=h.mean(0,keepdim=True)
    if zero:h=t.zeros_like(h)
    out={}
    for k in range(1,8):
        h=h+net.blocks[0](h)
        if k+1 in depths:out[k+1]=h.mean(0)
    return out

def synthetic(net,low,high,depths):
    g=t.Generator().manual_seed(97132)
    h=net.embed(t.randint(low,high,(8,4096),generator=g))
    out={}
    for k in range(1,8):
        a,b=h.chunk(2,-1)
        z=t.cat([a,b.roll(1<<(k-1),1)],-1)
        h=z+net.blocks[0](z)
        if k+1 in depths:out[k+1]=h.mean((0,1))
    return out

def estimate(net,dev,depths,mode):
    sums=collections.defaultdict(list)
    for x in dev.long().split(16):
        for d,p in prefixes(net,x,depths).items():
            sums[d].append(p.mean(1))
    summaries={d:t.cat(parts) for d,parts in sums.items()}
    mapping={}
    order=t.randperm(len(dev),generator=t.Generator().manual_seed(5738))
    def add(name,states):
        mapping[name]={d:states[6]-states[d] for d in depths if d!=6}
    add('mean',{d:v.mean(0) for d,v in summaries.items()})
    for n in (1,4,16):
        add(f'windows{n}',{d:v[order[:n]].mean(0) for d,v in summaries.items()})
    add('const_ascii',constants(net,32,127,depths))
    add('const_bytes',constants(net,0,256,depths))
    add('mean_embed',constants(net,0,256,depths,True))
    add('zeros',constants(net,0,256,depths,True,True))
    add('iid_ascii',synthetic(net,32,127,depths))
    add('iid_bytes',synthetic(net,0,256,depths))
    mapping['ffn_bias']={d:(6-d)*net.blocks[0][-1].bias for d in depths if d!=6}
    controls={}
    gen=t.Generator().manual_seed(29774)
    for d,b in mapping['mean'].items():
        v=t.randn(64,generator=gen)
        controls[d]=dict(raw=t.zeros_like(b),mean=b,const_ascii=mapping['const_ascii'][d],iid_ascii=mapping['iid_ascii'][d])
        if d!=4:controls[d]['linear_from_d4']=mapping['mean'][4]*((6-d)/2)
        if mode=='tied' and d in (4,8):
            controls[d].update({name:direct[d] for name,direct in mapping.items()})
            controls[d].update(reverse=-b,half=b*.5,double=b*2,
                               shuffle=b[t.randperm(len(b),generator=gen)],random=v*(b.norm()/v.norm()))
    return controls

def score(net,settings,split,tests,depths,mode):
    x=tests[split][0]
    if args.smoke:x=x[:4]
    preds=collections.defaultdict(list)
    dsums=collections.defaultdict(list)
    for xb in x.long().split(16):
        states=prefixes(net,xb,depths)
        y=xb[:,C].flatten()
        def record(key,value):
            logits=net.head(net.norm(value)).flatten(0,1)
            hit=logits.argmax(-1)==y
            bits=F.cross_entropy(logits,y,reduction='none')/math.log(2)
            result=t.stack((hit.float().view(-1,256).mean(1),bits.view(-1,256).mean(1)),1)
            preds[key].append(result.numpy())
        block=net.blocks[0]
        teacher=states[6]
        record('teacher',teacher+block(teacher))
        for d,methods in settings.items():
            value=states[d]
            diff=teacher-value
            b=methods['mean']
            centered=diff-diff.mean(-1,keepdim=True);bc=b-b.mean()
            state_error=[v.square().sum(-1).mean(1) for v in (diff,diff-b,centered,centered-bc)]
            dsums[d].append(t.stack(state_error,1).numpy())
            def emit(name,state):
                record(f'd{d}_{name}',state)
            for name,bias in methods.items():
                z=value+bias
                g=block(z)
                emit(name,z+g)
                if mode=='tied' and d in (4,8):
                    if name=='raw':emit('residual_only',z+b+g)
                    if name=='mean':emit('nonlinear_only',value+g)
            if mode=='tied' and d in (4,8):
                void=teacher-b
                emit('remove_from_teacher',void+block(void))
    arrays={k:np.concatenate(v) for k,v in preds.items()}
    for d,v in dsums.items():arrays[f'd{d}_err']=np.concatenate(v)
    return arrays

def verify(net,settings,x,depths):
    prev=prefixes(net,x,depths)
    changed=x.clone()
    i=t.arange(len(x));pos=(i*127)%256
    changed[i,pos+128]=(changed[i,pos+128]+113)%256
    after=prefixes(net,changed,depths)
    for d in depths:
        assert t.equal(prev[d][i,pos],after[d][i,pos])
    err=0.
    # A homogeneous field must give the same states as pointwise iteration.
    x=t.arange(8).view(-1,1).repeat(1,513)
    state=prefixes(net,x,depths)
    pred=constants(net,0,8,depths)
    for d in depths:
        err=max(err,float((state[d][:,0,:].mean(0)-pred[d]).abs().max()))
    # Equivalence of the constant addition and changing the final prefix bias.
    for d in settings:
        k=d-1
        h=net.embed(x)
        for j in range(1,k+1):
            a,b=h.chunk(2,-1)
            z=t.cat([a,b.roll(1<<(j-1),1)],-1)
            f=net.blocks[0](z)
            if j==k:f=f+settings[d]['mean']
            h=z+f
        p=t.cat([h[:,127:383,:32],h[:,128+(1<<k):384+(1<<k),32:]],-1)
        err=max(err,float((p-state[d]-settings[d]['mean']).abs().max()))
        # Both LayerNorms agree after adding an arbitrary sample-dependent all-ones vector.
        def decode(z):return net.head(net.norm(z+net.blocks[0](z)))
        displacement=t.linspace(-1.,1.,p.shape[1]).reshape(1,-1,1)
        err=max(err,float((decode(p+displacement)-decode(p)).abs().max()))
    assert err<1e-4,err
    return err

def run(mode,seed,dev,tests):
    key=f'offset-{mode}-s{seed}'
    report=OUT/(key+'.json')
    if report.exists() and report.with_suffix('.npz').exists():return
    start=time.monotonic()
    depths=(4,8,6,3,5,7) if mode=='tied' else (4,8,6)
    net=load_net(mode,seed)
    summary=dict(mode=mode,seed=seed,depths=depths,dev_sha=phase.arrayhash(dev),evalsha={},fields=FIELDS,
                 dev_n=256*len(dev),worst=0.,reference_error=0.,smoke=args.smoke,relations={},numerical={})
    settings=estimate(net,dev,depths,mode)
    for d,methods in settings.items():
        b=methods['mean']
        summary['relations'][d]={}
        for name,val in methods.items():
            summary['relations'][d][name]=dict(discrepancy=float((val-b).norm()/b.norm()),
                cosine=float(F.cosine_similarity(val,b,dim=0)),norm=float(val.norm()))
    summary['worst']=verify(net,settings,dev[:4].long(),depths)
    previous=args.source/f'loop-{mode}-s{seed}.json'
    prev=json.loads(previous.read_text())
    with np.load(previous.with_suffix('.npz')) as file:base=dict(file)
    raw={}
    for d,methods in settings.items():
        for name,val in methods.items():raw[f'bias{d}_{name}']=val.numpy()
    for split,(x,g) in tests.items():
        sha=phase.arrayhash(x)
        assert prev['eval'][split]['sha']==sha and np.array_equal(g,base[split+'_docs'])
        summary['evalsha'][split]=sha
        per=score(net,settings,split,tests,depths,mode)
        raw[split+'_docs']=g[:len(per['teacher'])]
        for label,y in per.items():
            assert y.shape==(len(raw[split+'_docs']),4 if label.endswith('_err') else 2) and np.isfinite(y).all()
            raw[split+'_'+label]=y
            align={'teacher':'r32',**{f'd{d}_raw':f'r{1<<(d-1)}' for d in settings}}
            if label in align and align[label] in prev['heads']:
                prior=base[split][:len(y),prev['heads'].index(align[label]),:2]
                depth=6 if label=='teacher' else int(label.split('_')[0][1:])
                check=fp_check.compare(prior,y,x[:len(y)],net.state_dict(),depth)
                summary['numerical'][split+'_'+label]=check
                summary['reference_error']=max(summary['reference_error'],check['bpb_error'])
        for d in (4,8):
            pairs={k:v for k,v in per.items() if k.startswith(f'd{d}_') and not k.endswith('_err')}
            print(key,split,'elapsed',round(time.monotonic()-start,1),'D',d,
                  ' '.join(f'{name}={100*y[:,0].mean():.3f}' for name,y in pairs.items()),flush=True)
    assert summary['reference_error']<1e-4,summary
    summary['elapsed']=time.monotonic()-start
    np.savez_compressed(report.with_suffix('.npz'),**raw)
    report.write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    assert not phase.SMOKE,'Use the --smoke flag here instead of setting SMOKE'
    train,dev,tests=phase.corpora()
    del train
    if args.smoke:dev=dev[:16]
    print('dev',len(dev),phase.arrayhash(dev),flush=True)
    for mode in args.modes:
        for seed in args.seeds:
            run(mode,seed,dev,tests)
