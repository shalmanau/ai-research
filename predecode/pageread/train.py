from pageread.net import *
import time,csv,sys
def learn(method,seed,epochs=36,width=24,path=None):
    t0=time.monotonic();fit=Data('fit');dev=Data('dev')
    assert set(fit.group).isdisjoint(dev.group) and set(fit.doc).isdisjoint(dev.doc)
    t.manual_seed(seed)
    net=Reader(width).to(memory_format=t.channels_last)
    opt=t.optim.AdamW(net.parameters(),lr=2.5e-3,weight_decay=.002)
    print('start',method,seed,epochs,width,'parameters',sum(p.numel() for p in net.parameters()),flush=True)
    root=Path('results')
    path=path or f'bx-{method}-{seed}'
    rows=[]
    for e in range(epochs):
        net.train()
        lr=.003*min((e+1)/2,.06+.94*(1+math.cos(math.pi*max(0,(e-epochs*.25))/(epochs*.75)))/2)
        for group in opt.param_groups:group['lr']=lr
        losses=[];nseen=0
        for ix,g,n in fit.batches(seed+100*e):
            x=fit.fetch(ix,g,n,None)
            opt.zero_grad(set_to_none=True)
            out=net(x,g,n,method)
            loss=ctc(out,fit.labels[ix],fit.lengths[ix])
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item());nseen+=len(ix)
        assert nseen==fit.n
        if e<3 or e+1==epochs or (e+1)%3==0:
            with t.inference_mode():
                out=infer(dev,net,method)
                pred=decode(out)
                hit=pred==dev.target
                devloss=ctc(out,dev.labels,dev.lengths).item()
                v=dict(method=method,seed=seed,epoch=e+1,lr=lr,loss=np.mean(losses),
                      dev_loss=devloss,fields=dev.n,success=hit.sum(),rate=hit.mean(),
                      uniq=hit[dev.uniq].mean(),page=np.mean([hit[d].all() for d in dev.docs]),
                      seconds=round(time.monotonic()-t0,2))
                rows.append(v)
                print(method,seed,'step',e+1,round(v['loss'],4),round(v['dev_loss'],4),
                      round(v['rate'],4),round(v['uniq'],4),v['seconds'],flush=True)
                with open(root/(path+'-curve.csv'),'w') as f:
                    w=csv.DictWriter(f,fieldnames=list(v));w.writeheader();w.writerows(rows)
                t.save(dict(method=method,seed=seed,width=width,epoch=e+1,state=net.state_dict()),C/(path+'.pt'))
    return net
if __name__=='__main__':
    methods=sys.argv[1].split(',')
    for m in methods:learn(m,*map(int,sys.argv[2:]))
