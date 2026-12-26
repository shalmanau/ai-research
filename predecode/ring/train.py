"""Matched steps, same examples, sparse MLM output and common evaluation positions."""
from contextlib import nullcontext
import time,os,json,math,random
import numpy as np,torch as t,torch.nn.functional as F
def chunks(seq,n,N,seed):
    # Non-overlapping windows sampled without replacement.
    g=t.Generator().manual_seed(seed)
    q=seq[:(len(seq)//N)*N].view(-1,N)
    return q[t.randperm(len(q),generator=g)[:n]]
def mask_items(x,p,g):
    N=x.numel();k=round(p*N)
    ix=t.randperm(N,device=x.device,generator=g)[:k]
    z=x.clone().view(-1)
    z[ix]=0
    return z.reshape(x.shape),ix
def context(dev):
    return t.autocast('cuda',dtype=t.float16) if dev.startswith('cuda') else nullcontext()
def sync_device(dev):
    if dev.startswith('cuda'):t.cuda.synchronize()
@t.inference_mode()
def score_model(net,v,dev,mb=48):
    net.eval();n,N=v.shape
    exact=net.mode=='mlm'
    loss=[];acc=[];rank5=[]
    for i in range(0,n*(N if exact else 1),mb):
        if exact:
            u=t.arange(i,min(i+mb,n*N))
            target=v[u//N,u%N].to(dev)
            ids=v[u//N].clone()
            ids[t.arange(len(u)),u%N]=0
            ids=ids.to(dev);index=(t.arange(len(u))*N+u%N).to(dev)
        else:
            ids=v[i:i+mb].to(dev);target=ids.reshape(-1);index=None
        with context(dev):
            a=net(ids,index).view(-1,net.V)
        a=a.float()
        loss.append(F.cross_entropy(a,target,reduction='none').cpu())
        top=a.topk(5,-1).indices
        acc.append((top[:,0]==target).cpu())
        rank5.append((top==target[:,None]).any(-1).cpu())
    net.train()
    return dict(nll=t.cat(loss).reshape(n,N).numpy(),correct=t.cat(acc).reshape(n,N).numpy(),hit5=t.cat(rank5).reshape(n,N).numpy())
def train(mode,data,dev,cfg,seed=139):
    N=cfg['N'];B=cfg['B'];steps=cfg['steps'];rate=cfg['rate'];V=cfg['V']
    t.manual_seed(seed)
    kind='mlm' if mode.startswith('mlm') else mode
    net=RingLM(kind,**{k:cfg[k] for k in ('N','D','H','V','L')}).to(dev)
    count=sum(p.numel() for p in net.parameters())
    label=f"{mode}-{seed}"
    opt=t.optim.AdamW(net.parameters(),lr=rate,betas=(.9,.98),weight_decay=.03)
    scaler=t.amp.GradScaler('cuda',enabled=dev.startswith('cuda'),init_scale=512)
    gen=t.Generator(device=dev).manual_seed(seed*41+495)
    trainset=data['train'].to(dev)
    first=t.randint(len(trainset)-N,(steps,B),generator=gen,device=dev)
    pos=t.arange(N,device=dev)[None]
    history=[];losses=[];skips=0
    sync_device(dev);tic=time.monotonic()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr']=rate*min(1,(i+1)/max(10,.06*steps))*(.15+.85*math.cos(math.pi*i/(2*steps))**2)
        x=trainset[first[i,:,None]+pos]
        if kind=='mlm':
            corrupted,ix=mask_items(x,float(mode[3:])/100.,gen)
            y=x.reshape(-1)[ix]
        elif kind=='causal':
            corrupted=x;ix=None;y=x.reshape(-1).clone();y[::N]=-100
        else:corrupted=x;ix=None;y=x.reshape(-1)
        with context(dev):
            pred=net(corrupted,ix).reshape(-1,V)
            loss=F.cross_entropy(pred,y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        t.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        old=scaler.get_scale()
        scaler.step(opt);scaler.update()
        if scaler.get_scale()<old:skips+=1
        losses.append(float(loss.detach()))
        if (i+1)%max(10,steps//10)==0 or i in [0,19,steps-1]:
            sync_device(dev)
            row=dict(step=i+1,loss=float(np.mean(losses)),seconds=time.monotonic()-tic)
            print(label,row,flush=True)
            assert np.isfinite(row['loss'])
            history.append(row);losses=[]
    sync_device(dev);wall=time.monotonic()-tic
    rec=dict(mode=mode,seed=seed,params=count,training=history,train_seconds=wall,skipped=skips,config=cfg,
             device=t.cuda.get_device_name() if dev.startswith('cuda') else 'cpu',torch=t.__version__,eval={})
    if kind!='mlm':
        delta=invariance(net,dev)
        rec['delta']=float(delta.max())
        assert rec['delta']==0.
    t.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/(label+'.pt'))
    for split,seed0 in [('test',231),('news',281)]:
        v=chunks(data[split],cfg['eval'],N,seed0)
        sync_device(dev);start=time.monotonic()
        stats=score_model(net,v,dev,mb=cfg['evalbatch'])
        sync_device(dev);seconds=time.monotonic()-start
        record={k:float(np.mean(z[:,1:-1])) for k,z in stats.items()}
        record['seconds']=seconds
        rec['eval'][split]=record
        np.savez_compressed(out/(label+'-'+split+'.npz'),**stats)
        print(split,label,record,flush=True)
    (out/(label+'.json')).write_text(json.dumps(rec,indent=2))
    print('done',label,flush=True)
