"""Paired tree vs single-branch throughput. All modes use the same verified attention implementation."""
import sys,time,gc,random,json,platform,os,traceback
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from guard.runlive import SETS,MODELS,fetch_model,get_table,inputs,sha,data
from guard.tree_engine import TreeEngine,Layout,t
from guard.tree_policy import Policy,POLICIES,audit

def sync(device):
    if device=='cuda':t.cuda.synchronize()

def trial(e,p,lex,mode,limit):
    wall=time.perf_counter;start=wall()
    z=Policy(mode,p,lex)
    last=p[-1];prefix=len(p)-1;out=[]
    network=0.;peak=total=over=0
    while len(out)<limit:
        left=limit-len(out)
        tree=z.plan(left,e.eos)
        layout=Layout(last,tree,prefix+len(out))
        peak=max(peak,layout.n-1);total+=layout.n-1;over+=layout.n>9
        b=wall();block=e.step(layout,left)
        network+=wall()-b
        last=block[-1];out.extend(block)
        stop=last in e.eos or len(out)>=limit
        z.commit(block,stop)
        if stop:break
    sync(e.device);elapsed=wall()-start
    row=dict(mode=mode,calls=len(z.ends),tokens=len(out),ended=last in e.eos,nodes=total,
             positions=len(z.ends)+total,seconds=elapsed,overhead=elapsed-network,extra=z.extra,
             extra_steps=z.extra_steps,paths_extra=z.changes,max_nodes=peak,over=over,refreshes=z.refreshes,
             sha=sha(np.asarray(out,dtype='<i4').tobytes()))
    return row,out,z.ends

@t.inference_mode()
def live(device,n,seconds,tag='q',limit=96,threads=2,offset=26):
    start=time.monotonic();t.set_num_threads(threads)
    assert device in ('cpu','cuda')
    t.backends.cuda.matmul.allow_tf32=False
    root=data.CACHE;root.mkdir(exist_ok=True,parents=True)
    file=Path.cwd()/('cd-hardware-'+device+'-'+tag+'.json')
    modeldir=fetch_model(tag,root)
    tok=Tokenizer.from_file(str(modeldir/'tokenizer.json'))
    allrows={};hashes={}
    for task in SETS:
        allrows[task],hashes[task]=inputs(root,tok,task,n+1,offset)
    opt=dict(model=MODELS[tag],n=n,offset=offset,limit=limit,width=4,threads=threads,
             torch=str(t.__version__),numpy=str(np.__version__),platform=platform.platform(),cpu=platform.processor(),
             device=device,gpu=t.cuda.get_device_name(0) if device=='cuda' else '',
             prompt_sets=hashes,policies=POLICIES,time_limit=seconds,precision='float32')
    t0=time.monotonic();lex=get_table(root)
    opt['table_size']=len(lex.rows)
    opt['table_setup_s']=time.monotonic()-t0
    gc.collect()
    print('vocabulary',len(lex.rows),'setup',round(opt['table_setup_s'],1),flush=True)
    model=TreeEngine(modeldir,cap=448,device=device)
    print('verifier',model.l,model.width,'threads',t.get_num_threads(),flush=True)
    try:
        model.capture(range(1,10))
    except RuntimeError as err:
        print('CUDA graph unavailable. Use eager for every arm.',type(err).__name__,flush=True)
        model.graphs={}
    opt['graph_shapes']=sorted(model.graphs)
    print('CUDA graph shapes',opt['graph_shapes'],flush=True)
    # Check every shape against an ordinary, unbranched forward pass. No timing here.
    p=allrows['arc'][0][2]
    base=p[:-10]
    assert len(base)>1
    model.prompt(base)
    pref=len(base)-1
    for m in range(1,10):
        layout=Layout(base[-1],{},pref,m)
        refs=model.forward(t.tensor([base[-1]],device=device),pref).argmax(-1).tolist()[0]
        assert model.step(layout,1)==[refs]
    print('all possible graph widths agree at the first greedy position',flush=True)
    for task in SETS:
        p=allrows[task][0][2]
        model.prompt(p);cache=model.cache[:,:,:,:len(p)-1,:].clone()
        small=[trial(model,p,lex,arm,10) for arm in ['closed','pair','single','ranked']]
        for report,out,ends in small:audit(p,out,lex,report['mode'],ends,model.eos)
        assert t.equal(cache,model.cache[:,:,:,:len(p)-1,:])
        print('warm',task,[(a['mode'],a['calls'],round(a['seconds'],3),a['sha'][:9]) for a,*_ in small],flush=True)
    opt['warm_start_s']=time.monotonic()-start
    rows=[];rng=random.Random(301069);order=list(POLICIES);rng.shuffle(order)
    def save(complete):
        payload=dict(meta=opt,rows=rows,complete=complete,elapsed=time.monotonic()-start)
        temp=file.with_suffix('.partial')
        temp.write_text(json.dumps(payload,allow_nan=False,sort_keys=True,separators=(',',':')));temp.replace(file)
    for rep in range(1,n+1):
        block=time.monotonic();tasks=list(SETS);rng.shuffle(tasks)
        for task in tasks:
            i,key,p=allrows[task][rep]
            gc.collect();sync(device)
            pre=time.perf_counter();model.prompt(p);sync(device);prompt_s=time.perf_counter()-pre
            cache=model.cache[:,:,:,:len(p)-1,:].clone()
            shift=(list(SETS).index(task)+rep)%len(order)
            arms=order[shift:]+order[:shift]
            if ((rep-1)//len(order))%2:arms.reverse()
            reports=[]
            for arm in arms:
                sync(device)
                r=trial(model,p,lex,arm,limit)
                assert t.equal(cache,model.cache[:,:,:,:len(p)-1,:])
                reports.append(r)
            ref=next(z[1] for z in reports if z[0]['mode']=='single')
            checks=[]
            for r,out,ends in reports:
                r.update(audit(p,out,lex,r['mode'],ends,model.eos))
                if out==ref:r['divergence']=None
                else:
                    r['divergence']=next((d for d,(a,b) in enumerate(zip(ref,out)) if a!=b),min(len(ref),len(out)))
                checks.append(r)
            rows.append(dict(task=task,index=i,rep=rep,code=key,prompt_s=prompt_s,length=len(p),data=checks))
            save(False)
            print('trial',rep,task,'n',len(ref),'same',sum(r['divergence'] is None for r in checks),
                  'spent',round(time.monotonic()-start,1),flush=True)
        passed=time.monotonic()-start
        if rep<n and passed+max(passed-opt['warm_start_s'],.1)/rep*1.35>seconds:
            print('budget',rep,n,round(time.monotonic()-block,1),flush=True);break
    save(rep==n);print('finished',len(rows),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':live(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
