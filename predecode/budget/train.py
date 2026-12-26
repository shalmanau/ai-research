"""One reproducible update schedule with identical examples, depths and initial weights across arms."""
from network import *
from pathlib import Path
import numpy as np
import time,os,json,hashlib,copy,csv
def digest(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def build(seed,cfg):
    # Equivalent initialization on both GPU workers, independent of creation order.
    g=t.Generator(device='cpu').manual_seed(seed)
    m=Decoder(cfg)
    with t.no_grad():
        for name,p in sorted(m.named_parameters()):
            if p.ndim>1:p.normal_(mean=0.,std=.02,generator=g)
    return m
def curriculum(n,seed,fixed=None):
    if fixed is not None:return [fixed]*n
    assert n%4==0
    g=np.random.default_rng(seed)
    return list(map(int,np.concatenate([g.permutation([3,5,7,9]) for _ in range(n//4)])))
def dump(path,table):
    if not table:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
def windows(raw,T):
    x=t.as_tensor(np.asarray(raw,dtype=np.int32))
    y=x[:((len(x)-1)//T)*T+1]
    return y.unfold(0,T+1,T)
def eval_dataset(val,cfg,batch,dev,steps=4,offset=0):
    return windows(val,cfg.T)[offset:offset+steps*batch].to(device=dev,dtype=t.long)
@t.inference_mode()
def measure(m,mode,v,k,hint=None):
    y=m(v[:,:-1],k,mode,hint)
    truth=v[:,1:]
    loss=F.cross_entropy(y.flatten(0,1),truth.flatten(),reduction='none').view_as(truth)
    return t.stack([loss,(truth==y.argmax(2)).float()],2)
def train(train_data,val,dest,mode,seed=21713,device='cpu',steps=2048,batch=64,cfg=Config(),lr=.0025,watch=256,fixed=None):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    name=mode+'-'+str(fixed or 'mix')+'-'+str(seed)
    cpu=build(seed,cfg);init=digest(cpu)
    ks=curriculum(steps,seed+7,fixed)
    active=trainable(cpu,mode)
    count=sum(p.numel() for p in active)
    train_x=windows(train_data,cfg.T)
    val_x=eval_dataset(val,cfg,batch,device,2)
    assert steps*batch<=len(train_x)
    # The first N windows are identical across runs; shuffle their order per seed.
    idx=np.random.default_rng(seed+11).permutation(steps*batch).astype('int64')
    train_x=train_x[t.as_tensor(idx)].to(device=device,dtype=t.long).view(steps,batch,cfg.T+1)
    gpu='cuda' in device
    # Backend emulation on T4 should not be mistaken for native BF16 tensor cores.
    use_bf=gpu and t.cuda.get_device_capability(device)[0]>=8 and t.cuda.is_bf16_supported()
    use_amp=gpu
    m=cpu.to(device)
    active=trainable(m,mode)
    decay=[p for p in active if p.ndim==2]
    nodecay=[p for p in active if p.ndim!=2]
    opt=t.optim.AdamW([dict(params=decay,weight_decay=.08),dict(params=nodecay,weight_decay=0.)],
                      lr=lr,betas=(.9,.95),eps=1.e-8,fused=gpu)
    scaler=t.amp.GradScaler('cuda',enabled=gpu and not use_bf,init_scale=512.)
    params=dict(run=name,initial=init,config=asdict(cfg),parameters=count,mode=mode,seed=seed,
             steps=steps,batch=batch,tokens=steps*batch*cfg.T,total_calls=sum(ks),
             fixed=fixed,lr=lr,torch=str(t.__version__),mixed=use_amp,bfloat16=use_bf,
             schedule=hashlib.sha256(np.array(ks,dtype='<u2').tobytes()).hexdigest(),
             order=hashlib.sha256(idx.tobytes()).hexdigest())
    print('train',device,params,flush=True)
    rows=[];tic=time.perf_counter();records=[];redos=[]
    warm=max(4,steps//20)
    for it,k in enumerate(ks,1):
        frac=(it-warm)/(steps-warm)
        coef=(it/warm if it<=warm else .1+.9*(.5+.5*math.cos(frac*math.pi)))
        for g in opt.param_groups:g['lr']=lr*coef
        v=train_x[it-1]
        # If a mixed-precision overflow occurs replay the same batch, keeping compute-matched exposures.
        for retry in range(10):
            opt.zero_grad(set_to_none=True)
            with t.autocast('cuda',enabled=use_amp,dtype=t.bfloat16 if use_bf else t.float16):
                logits=m(v[:,:-1],k,mode)
                loss=F.cross_entropy(logits.flatten(0,1),v[:,1:].flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=t.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=not scaler.is_enabled())
            old=scaler.get_scale()
            scaler.step(opt);scaler.update()
            if old<=scaler.get_scale():break
        else:raise ArithmeticError('Unstable gradients')
        if retry:redos.append([it,int(k),retry])
        records.append(t.stack([loss.detach(),norm.detach()]))
        if it==1 or it%watch==0 or it==steps:
            tr=t.stack(records).mean(0).cpu().tolist();records=[]
            assert np.isfinite(tr).all()
            check=[]
            for vx in val_x.split(batch):check.append(measure(m,mode,vx,fixed or 6).mean((0,1)))
            ce,acc=t.stack(check).mean(0).cpu().tolist()
            row=dict(run=name,step=it,k=k,train=tr[0],grad=tr[1],launches=retry+1,nll=ce,accuracy=acc,seconds=time.perf_counter()-tic)
            rows.append(row);dump(dest/(name+'.csv'),rows)
            print('progress',name,it,*[round(x,4) for x in (tr[0],ce,acc,row['seconds'])],flush=True)
    params['seconds']=rows[-1]['seconds']
    params['replays']=redos
    params['extra_passes']=sum(k*r for i,k,r in redos)
    params['result']=digest(m)
    (dest/(name+'.json')).write_text(json.dumps(params,indent=2))
    t.save({k:v.detach().cpu() for k,v in m.state_dict().items()},dest/(name+'.pt'))
    return m,name
if __name__=='__main__':
    t.set_num_threads(1)
    data=np.load('cache/budget/pilot.npz')
    cfg=Config(width=96,heads=3,ff=256,depth=2,T=64)
    train(data['train'],data['val'],'reports/budget/smoke','clock',steps=320,batch=8,cfg=cfg,watch=40)
