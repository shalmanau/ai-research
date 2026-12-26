"""Interventions at constant true computation, including intentionally mismatched budget hints."""
from train import *
KGRID=[3,4,5,6,7,8,9,10,12,16]
SCORES=['nll','accuracy','nll_early','nll_late','norm0','norm_rest','turn0','turn_rest']
def readings(m,v,x,xlast):
    truth=v[:,1:]
    logits=m.read(x)
    ce=F.cross_entropy(logits.flatten(0,1),truth.flatten(),reduction='none').view_as(truth)
    acc=(truth==logits.argmax(-1)).float()
    cos=F.cosine_similarity(x,xlast,dim=-1)
    return t.stack([ce.mean(1),acc.mean(1),ce[:,:16].mean(1),ce[:,16:].mean(1),
        x[:,0].norm(dim=-1),x[:,1:].norm(dim=-1).mean(1),cos[:,0],cos[:,1:].mean(1)],dim=1)
def matrix(m,v,mode,hint,depths,transform=None):
    prev=None;out=[]
    for i,h in enumerate(m(v[:,:-1],max(depths),mode,hint=hint,retain=True)):
        if i in depths:out.append(readings(m,v,h,prev))
        prev=h
    return t.stack(out,0)
def counterfactual(m,v,mode,k,s,when,what):
    # For post-hoc intervention, scale relative to the ACTUAL training horizon.
    x=m.enter(v[:,:-1])
    for step in range(k):
        if step==when:
            ratio=(k-when)/(s-when)
            if what=='first':x=t.cat([x[:,:1]*ratio,x[:,1:]],1)
            elif what=='scale':x=x*ratio
            elif what=='rest':x=t.cat([x[:,:1],x[:,1:]*ratio],1)
            else:raise KeyError(what)
        y=m.advance(x)
        if step==k-1:return readings(m,v,y,x)
        x=y
@t.inference_mode()
def evaluate(m,dest,run,mode,val,dev='cpu',batch=32,neval=512,fixed=None):
    m.eval();dest=Path(dest)
    # First 256 windows are excluded because batches from that prefix appear in diagnostics.
    v=eval_dataset(val,m.cfg,batch,dev,steps=neval//batch,offset=256)
    assert len(v)==neval
    small=min(128,neval)
    tic=time.perf_counter();results=[];metrics={}
    def submit(name,depth,hint,local):
        key='-'.join(map(str,(name,depth,hint)))
        assert key not in metrics
        a=local.float().cpu().numpy();assert np.isfinite(a).all()
        metrics[key]=a;means=a.astype('d').mean(0)
        results.append(dict(run=run,arm=name,k=depth,hint=hint,n=len(a),**dict(zip(SCORES,means))))
    aware=mode not in ('free','fixed')
    if aware:
        for hint in KGRID:
            w=t.cat([matrix(m,b,mode,hint,[hint])[0] for b in v.split(batch)])
            submit('primary',hint,hint,w)
        for hint in [3,6,9,12]:
            panel=t.cat([matrix(m,b,mode,hint,KGRID) for b in v[:small].split(batch)],1)
            for k,arr in zip(KGRID,panel):submit('hint',k,hint,arr)
    else:
        panel=t.cat([matrix(m,b,mode,6,KGRID) for b in v.split(batch)],1)
        for k,arr in zip(KGRID,panel):submit('primary',k,0,arr)
        # Intervene on a fixed-depth model without re-training a single weight.
        if fixed is not None:
            for k in [3,4,5,6,7,8,10,12]:
                if k==fixed:continue
                for when in (1,2):
                    for what in ('first','scale','rest'):
                        w=t.cat([counterfactual(m,b,mode,k,fixed,when,what) for b in v[:small].split(batch)])
                        submit(what,k,when,w)
    dump(dest/(run+'-eval.csv'),results)
    np.savez_compressed(dest/(run+'-eval.npz'),**metrics)
    print('eval',run,len(results),round(time.perf_counter()-tic,2),np.round([a['nll'] for a in results[:10]],4),flush=True)
    return results

if __name__=='__main__':
    t.set_num_threads(1)
    data=np.load('cache/budget/pilot.npz')
    folder=Path('reports/budget/smoke')
    name='clock-mix-21713';obj=json.loads((folder/(name+'.json')).read_text())
    m=Decoder(Config(**obj['config']))
    m.load_state_dict(t.load(folder/(name+'.pt'),map_location='cpu',weights_only=True))
    evaluate(m,folder,name,'clock',data['val'],batch=4,neval=16)
