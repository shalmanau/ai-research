"""BJ. Paired, byte-identical string test with exact probabilities for two valid token sequences."""
from wordrun import *
from wordvariants import variants,describe,books
def dual_score(net,x,history,gold,other):
    fixed=dict(zip(DEPTHS,x))
    keys=[];stats=[]
    for name,l in rules(net,fixed,history):
        # Even positions predict the first piece. The same logits give the probability of the canonical token.
        z=l.log_softmax(-1)
        p=l.argmax(1)
        a,b=p[::2],p[1::2]
        nll_alt=-z.gather(1,other[:,None]).reshape(-1,2).sum(1)
        nll_atom=-z[::2].gather(1,gold[:,None]).squeeze(1)
        exact_alt=(a==other[::2])&(b==other[1::2])
        exact_single=a==gold
        stats.append(t.stack([nll_atom,nll_alt,exact_single.float(),exact_alt.float(),(a==other[::2]).float()],1))
        keys.append(name)
    return keys,t.stack(stats)
@t.inference_mode()
def identical(net,dest,plan=None,limit=None):
    raw=build(net.tok,'lambada');series,controls=variants(net.tok,raw)
    reader=History(net.tok)
    features={q['index']:q for q in controls}
    for case,data in series.items():
        if plan is not None:assert describe(data)==plan[case]
        if limit:data=data[:limit]
        ordered=[];out=[];tic=time.monotonic()
        for i,b in enumerate(groups(data,1536)):
            x,past,truth=trace(net,b,DEPTHS)
            target=t.as_tensor([features[e.i]['gold'] for e in b],device=net.dev)
            ids=t.as_tensor(truth,device=net.dev)
            assert len(ids)==len(b)*2 and (target!=ids[::2]).all()
            for j in range(0,len(b),32):
                sl=slice(2*j,2*(j+32))
                masks=reader.masks(past[sl],net.dev)
                keys,z=dual_score(net,x[:,sl],masks,target[j:j+32],ids[sl])
                if not out:names=keys
                assert names==keys and t.isfinite(z).all()
                out.append(z.cpu().numpy())
            ordered.extend(b)
            if i%24==0:print(case,len(ordered),round(time.monotonic()-tic,1),flush=True)
        a=np.concatenate(out,axis=1)
        both=a[:,:,2]+a[:,:,3];assert both.max()<=1
        assert np.all(np.logaddexp(-a[:,:,0],-a[:,:,1])<=1.e-6)
        indices=[e.i for e in ordered]
        meta={k:[features[j][k] for j in indices] for k in ('distance','control_distance','len_diff','case_diff')}
        np.savez_compressed(Path(dest)/(case+'.npz'),index=indices,group=[r.group for r in ordered],methods=names,stats=a,**meta)
        print('finished',case,len(indices),flush=True)
@t.inference_mode()
def normal(net,name,dest,plan=None,count=None):
    if name=='books':
        rows=books(net.tok)
    else:
        rows=build(net.tok,name)
    if plan and name in plan:assert describe(rows)==plan[name]
    if count:rows=rows[:count]
    reader=History(net.tok)
    tape=[];allrows=[]
    begin=time.monotonic()
    for i,b in enumerate(groups(rows,1536)):
        x,past,truth=trace(net,b,DEPTHS)
        for j in range(0,len(past),64):
            keys,q=measure(net,reader,x[:,j:j+64],past[j:j+64],truth[j:j+64])
            if not tape:names=keys
            assert names==keys
            tape.append(q)
        allrows.extend(b)
        if i%48==0:print(name,'read',len(allrows),'elapsed',round(time.monotonic()-begin,3),flush=True)
    assert len(rows)==len(allrows)
    archive(Path(dest)/(name+'.npz'),allrows,tape,names)
def job(dest,tasks,device,plan):
    t.set_num_threads(1)
    if 'cuda' in device:t.cuda.set_device(device)
    model=Llama(device)
    for name in tasks:
        if name=='identical':identical(model,dest,plan)
        else:normal(model,name,dest,plan)
if __name__=='__main__':
    t.set_num_threads(1)
    dest=Path('reports/native/wordpath/stress')
    dest.mkdir(parents=True,exist_ok=True)
    net=Llama()
    identical(net,dest,limit=3)
    normal(net,'lambada',dest,count=3)
