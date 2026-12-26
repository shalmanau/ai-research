"""Fit on one English training split, evaluate untouched weights on multiple readers."""
from controls import *
import gc
def root(model):
    return {'sm':'data/pilot','q05':'data/pilot','tiny':'data/tiny','raw':'data/raw','q15':'data/expand','sm17':'data/expand'}[model]
def base_root(model):return 'data/base' if model in ['sm','q05'] else root(model)
def loc(model,mode='att',seed=3,n=0,arch='conv'):
    return f'results/{model}_{mode}_{seed}_{n}_{arch}.pt'
def trained(model,mode='att',seed=3,n=0,arch='conv',verbose=0):
    p=loc(model,mode,seed,n,arch)
    if Path(p).exists():return restore(p)[0]
    print('training',p,time.strftime('%T'),flush=True)
    items=prepare(root(model),model,'learn',mode if mode not in ('lex','lexlm') else 'lm')
    if mode in ('lex','lexlm'):items=lexrows(items,mode)
    if n:items=items[:n]
    z=fit(items,seed=seed,epochs=10 if len(items)>=1536 else 15,arch=arch,verbose=verbose)
    store_net(p,z,mode,arch)
    return z
def collect(models,source,mode,seed=3,n=0,arch='conv',verbose=0):
    z=trained(source,mode,seed,n,arch,verbose)
    measures=[]
    for target in models:
        if not (Path(root(target))/(target+'-dev.npy')).exists():continue
        dev=prepare(root(target),target,'dev',mode if mode not in ('lex','lexlm') else 'lm')
        if mode in ('lex','lexlm'):dev=lexrows(dev,mode)
        ys=predict(z,dev)
        vals=evaluate(ys,dev,label=f'{source} {mode} {seed} {n} {arch}->{target}')
        measures.append(dict(source=source,target=target,mode=mode,seed=seed,n=n,arch=arch,EM=vals[0]*100,F1=vals[1]*100,start=vals[2]*100,end=vals[3]*100,hit=vals[4]*100))
    return measures
def matrix(sources,targets,modes,save):
    mp=[]
    for mode in modes:
        for source in sources:
            res=collect(targets,source,mode,verbose=(mode=='att'))
            mp+=res;dump_csv(f'results/{save}.csv',mp);gc.collect()
def base_eval(models,split='dev'):
    for tag in models:
        base=base_root(tag)
        for k in ('greedy','constrained'):
            p=Path(base)/(tag+'-'+split+'-'+k+'.json.gz')
            if not p.exists():continue
            u=json.load(gzip.open(p));rows=examples(split,len(u))
            assert all(data[0]==r['id'] for data,r in zip(u,rows))
            a=[data[1] for data in u]
            v=trace(rows,a,split)
            print(tag,split,k,len(u),'em/f1',np.round(v.mean(0)*100,2),'contain, len, cap',cap_file(tag,split,base,k),flush=True)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='base':base_eval(sys.argv[2:])
    elif cmd=='matrix':matrix(sys.argv[2].split(','),sys.argv[3].split(','),sys.argv[4].split(','),sys.argv[5])
