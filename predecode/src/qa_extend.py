"""Larger-training fixed comparisons for a preregistered span reader. All runs use CPU features for fulllearn."""
from experiments import *
from pathlib import Path
import gc
def check(tag,folder,n,mode='att',seed=3):
    key=f'{tag}-n{n}-{mode}-{seed}'
    path='results/'+key+'.pt'
    if Path(path).exists():return path
    entries=prepare('data/'+folder,tag,'learn',mode)
    assert len(entries)==n
    print('training',key,time.strftime('%T'),flush=True)
    net=fit(entries,seed=seed,epochs=10,arch='conv',verbose=1)
    store_net(path,net,mode,'conv')
    return path
def evaluate_more(tag,folder,n,tests,modes=('att','attplus','lmplus'),seed=3):
    files={}
    for mode in modes:
        files[mode]=check(tag,folder,n,mode,seed=seed);gc.collect()
    table=[];pairs=[]
    for group,splits in tests:
        key=f'{tag}-n{n}-{group}-s{seed}'
        vals={}
        for split in splits:
            rows,metrics,strings,_=evaluate_run('data/'+group,tag,split,files,save=False)
            if 'greedy' in strings:
                lang=lang_of(split)
                metrics['contains']=np.array([[float(content_hit(guess,row,lang))] for row,guess in zip(rows,strings['greedy'])])
            vals[split]=save_trace(key,split,rows,metrics)
        if 'nq' in vals:vals['both']=joined(vals['nq'],vals['nqs'])
        for name,value in vals.items():
            table.extend(summary(value))
            a={k:np.asarray(v) for k,v in value['metrics'].items()}
            for method in files:
                for base in ('greedy','constrained','contains','distil','lmplus'):
                    if base not in a or base==method:continue
                    y={method:a[method][:,:a[base].shape[1]],base:a[base]}
                    pairs.extend(one_pair(method,base,tag,name,y,value['groups']))
        dump_csv(f'results/qa-{tag}-n{n}-s{seed}.csv',table)
        dump_csv(f'results/qa-pairs-{tag}-n{n}-s{seed}.csv',pairs)
    print('complete',tag,n,time.strftime('%T'),flush=True)
if __name__=='__main__':
    dst=sys.argv[1]
    if dst=='fulllearn':
        evaluate_more('q05',dst,6144,[(dst,['dev']),('english',['test','nq','nqs'])])
    elif dst=='multi':
        evaluate_more('q05','fulllearn',6144,[('fulllearn',['dev']),('english',['test','nq','nqs']),
                 ('multi',['sber','x-ru','x-es','x-de','x-ar','x-zh'])])
    elif dst=='smol':evaluate_more('sm',dst,4096,[(dst,['dev','test'])])
    elif dst in ('q15','sm17'):evaluate_more(dst,'expand',3072,[('expand',['dev'])],('att','attplus'))
    else:raise KeyError(dst)
