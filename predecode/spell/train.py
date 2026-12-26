from dataset import *
from joins import *
import sys
t.set_num_threads(1)
def train(root,model,cfg,corpus,dev):
    seed=cfg['seed'];steps=cfg['steps'];R=cfg['R'];batch=cfg['batch'];T=cfg['sites'];rate=cfg['lr']
    gen=t.Generator().manual_seed(seed+223)
    t.manual_seed(seed+1)
    p=Path(root);p.mkdir(exist_ok=True,parents=True)
    opt=t.optim.AdamW(model.parameters(),lr=rate,betas=(.9,.98),weight_decay=.03,foreach=True)
    corpus=t.tensor(corpus,dtype=t.long)
    indices=t.randint(0,len(corpus)-2*R-T,(steps,batch),generator=gen)
    dev=t.tensor(dev,dtype=t.long)
    val=dev[:64*(T+2*R)].reshape(64,-1)
    t0=time.monotonic();records=[];losses=[]
    def checkpoint(step):
        with t.no_grad():
            model.eval()
            v=[]
            for x in val.split(batch):
                b,y,z=model(x)
                a=x[:,R:-R]
                _,l=model.objective(x)
                correct=(y[:,:,1:].argmax(-1)+1==a).float().mean()
                sel=a[:,:-1]!=a[:,1:]
                v.append([*l.tolist(),float(correct),float((z[sel]>0).float().mean())])
            v=np.mean(v,0)
            model.train()
        elapsed=time.monotonic()-t0
        print(step,'validation',np.round(v,4),'time',round(elapsed,2),flush=True)
        records.append(dict(step=step,val=v.tolist(),seconds=elapsed))
        ck=dict(cfg=cfg,state=model.state_dict(),records=records)
        t.save(ck,p/f'{step}.pt')
        (p/'stats.json').write_text(json.dumps(dict(cfg=cfg,records=records),indent=2))
    print(cfg,'params',sum(v.numel() for v in model.parameters()),flush=True)
    for k in range(steps):
        model.train()
        for g in opt.param_groups:g['lr']=rate*min(1,(k+1)/100)*(.32+.68*math.cos(math.pi*k/(steps*2))**2)
        x=corpus[indices[k,...,None]+t.arange(T+2*R)]
        opt.zero_grad(set_to_none=True)
        loss,lab=model.objective(x,eta=cfg.get('eta',.25))
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        losses.append(float(loss.detach()))
        if (k+1)%200==0 or k in (0,19,49,99):
            print(k+1,'loss',round(float(np.mean(losses)),4),'sec',round(time.monotonic()-t0,1),flush=True)
            assert np.isfinite(np.mean(losses))
            losses=[]
        if k+1 in (250,500,1000,2000,4000,8000,16000,steps):checkpoint(k+1)
def run(kind='shift',seed=821,D=96,R=16,steps=4000):
    cfg=dict(kind=kind,seed=seed,D=D,R=R,steps=steps,batch=12,sites=96,lr=.003)
    t.manual_seed(seed)
    model=JoinNet(**cfg)
    corpus=np.concatenate([stream(s) for s in ('train','news')])
    train('data/edits/'+kind+str(seed),model,cfg,corpus,stream('valid'))
if __name__=='__main__':run()
