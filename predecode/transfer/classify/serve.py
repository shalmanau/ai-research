"""Frozen classification transfer to a different tensor-axis convention, without target labels."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,time,json,csv,argparse
import numpy as np
import torch as t
from run import Collapse,CNN,layout,patches,features,image_file
from photo import index,format_values,TASKS,FRAMES
from arrange import make_address
from spatial import OUT,symmetries
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=Path('../data/classify'))
parser.add_argument('--tasks',nargs='+',default=list(TASKS))
parser.add_argument('--modes',nargs='+',default=['pixel','patch'])
parser.add_argument('--seeds',type=int,nargs='+',default=[173,821])
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--basic',action='store_true')
args=parser.parse_args()
if args.smoke:args.source=Path('cache/classify-smoke');args.seeds=[173]
dest=Path('cache/classify-smoke') if args.smoke else OUT
stem='basic' if args.basic else 'serve'

def make_input(x,mode):
    if mode=='patch':return np.ascontiguousarray(x)
    return np.ascontiguousarray(x.reshape(len(x),16,2,16,2,-1).transpose(0,1,3,2,4,5).reshape(len(x),256,-1))
def predict(model,order,y,mode):
    x=t.from_numpy(make_input(y,mode))
    z=x.index_select(1,order) if order is not None else x
    return t.cat([model(features(q)) for q in z.split(192)]).softmax(-1).numpy()
def adjust(x,route):
    return np.take_along_axis(x,route[:,:,None],axis=1)
def align(x,route):
    return np.take_along_axis(x,route[:,None,:,None],axis=2)
def entropy(p):return -(p*np.log(np.maximum(p,1.e-30))).sum(-1)
def extra_orient(model,order,incoming,base,d4):
    # Every candidate appears in the same context. Only unlabeled calibration data enter the choice.
    cal=incoming[:,:16];query=incoming[:,16]
    confidence=[];disagreement=[];answers=[]
    for op in d4:
        route=base[:,op]
        block=align(cal,route).reshape(-1,*cal.shape[2:])
        p=predict(model,order,block,'pixel').reshape(len(cal),16,-1)
        h=entropy(p).mean(1)
        confidence.append(-h)
        disagreement.append(entropy(p.mean(1))-h)
        answers.append(predict(model,order,adjust(query,route),'pixel'))
    p=np.stack(answers,1)
    c=np.stack(confidence,1);mi=np.stack(disagreement,1)
    n=np.arange(len(incoming))
    return dict(dp_entropy=p[n,c.argmax(1)],dp_info=p[n,mi.argmax(1)],dp_ensemble=p.mean(1)),c,mi,p

def measure(task,mode,seed,kind,test,labels):
    source=args.source/f'tree-{task}-{seed}'
    meta=json.loads(source.with_suffix('.json').read_text())
    assert bool(meta['smoke'])==args.smoke
    channels=test.shape[-1]
    if kind=='mse':
        order=layout(meta['shared']['order'])
        net=Collapse(8,channels,32,10)
    else:
        assert kind=='cnn'
        order=None
        net=CNN(channels,10,False)
    state=t.load(source.with_suffix('.pt'),weights_only=True,map_location='cpu')
    net.load_state_dict(state[kind]);net.eval()
    original=format_values(test,mode)
    with np.load(OUT/f'classes-{task}-{mode}.npz') as raw:
        items=raw['rows'];perm=raw['permutations'];sign=raw['signs']
        routes={k:raw[k].astype(int) for k in raw.files if k not in ('rows','permutations','signs','costs')}
    if task=='fashion':
        with np.load(OUT/f'classeszero-{task}-{mode}.npz') as raw:
            assert np.array_equal(items,raw['rows']) and np.array_equal(perm,raw['permutations'])
            assert np.array_equal(sign,raw['signs'])
            for key in list(routes):
                if key.startswith('dp'):
                    routes['open-'+key]=routes[key]
                    routes[key]=raw[key].astype(int)
                else:assert np.array_equal(routes[key],raw[key])
    if args.smoke:items=items[:5];perm=perm[:5];sign=sign[:5]
    L=perm.shape[-1];d4=symmetries(L//2)
    assert np.unique(items).size==17*len(items)
    incoming_index=np.stack([index(a,s) for a,s in zip(perm,sign)])
    answer={};times={};cs=[];mis=[];all_choices=[]
    def add(key,arr):
        assert np.isfinite(arr).all() and np.allclose(arr.sum(1),1.,atol=1.e-6)
        answer.setdefault(key,[]).append(arr)
    def clock(key,start):
        times[key]=times.get(key,0.)+(time.process_time_ns()-start)/1.e6
    # Hold the last sample out from alignment. Labels are not read until all predictions are saved.
    for i in range(0,len(items),64):
        sl=slice(i,min(i+64,len(items)))
        raw=original[items[sl]]
        perturbed=align(raw,incoming_index[sl])
        start=time.process_time_ns()
        add('original',predict(net,order,raw[:,16],mode))
        clock('original',start)
        for key,p in routes.items():
            tic=time.process_time_ns()
            idx=make_address(p[sl,:L],p[sl,L:])
            y=adjust(perturbed[:,16],idx)
            clock(key+'_gather',tic)
            tic=time.process_time_ns();add(key,predict(net,order,y,mode));clock(key+'_model',tic)
            if key=='dp':base=idx
        if mode=='pixel' and not args.basic:
            start=time.process_time_ns()
            extra,c,mi,options=extra_orient(net,order,perturbed,base,d4)
            for key,score in extra.items():add(key,score)
            cs.append(c);mis.append(mi);all_choices.append(options)
            clock('full_d4_sweep',start)
        if i%320==0:print(task,mode,kind,seed,i,len(items),flush=True)
    probs={k:np.concatenate(seq) for k,seq in answer.items()}
    y=labels[items[:,16]]
    clean=probs['original'].argmax(-1)
    if not args.smoke:
        with np.load(source.with_suffix('.npz')) as file:
            assert np.array_equal(file['labels'],labels)
            prior=file['pred_'+kind][items[:,16]]
            mismatch=np.flatnonzero(clean!=prior)
            if len(mismatch):
                sort=np.sort(probs['original'][mismatch],axis=1)
                assert np.max(sort[:,-1]-sort[:,-2])<1.e-4
                print('rounded',task,seed,kind,mismatch.tolist(),flush=True)
    extras={'D4confidence':np.concatenate(cs),'D4mutual':np.concatenate(mis),'D4answers':np.concatenate(all_choices)} if cs else {}
    names=list(probs)
    save=dest/f'{stem}-{task}-{mode}-{kind}-{seed}.npz'
    np.savez_compressed(save,methods=names,rows=items,labels=y,
                        probabilities=np.stack([probs[k] for k in names]),time_names=list(times),cpu_ms=list(times.values()),**extras)
    for k in ('original','unadjusted','directed','lda-low','dp','dp-directed','dp-position','dp_entropy','dp_info','dp_ensemble'):
        if k not in probs:continue
        ypred=probs[k].argmax(-1)
        print(k,round(np.mean(ypred==y)*100,2),round(np.mean(ypred==clean)*100,2),flush=True)

@t.inference_mode()
def run():
    for task in args.tasks:
        u,y=image_file(task,'test')
        test=patches(u).numpy();assert np.array_equal(make_input(format_values(test,'pixel'),'pixel'),test)
        for kind in (('mse','cnn') if task=='cifar' else ('mse',)):
            for mode in args.modes:
                for seed in args.seeds:
                    out=dest/f'{stem}-{task}-{mode}-{kind}-{seed}.npz'
                    if out.exists() and not args.smoke:continue
                    measure(task,mode,seed,kind,test,y)
if __name__=='__main__':run()
