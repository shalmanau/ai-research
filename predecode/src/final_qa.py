"""Fixed encoder baselines with retained paired, de-identified evaluation traces."""
from experiments import *
import re
def run(tag='q05',folder='english',modes=('att','all'),sources=None,key='4096'):
    if sources is None:sources=[tag]
    files={s+'-'+mode:loc(s,mode) for mode in modes for s in sources}
    if folder=='english':splits=['test','nq','nqs']
    elif folder=='multi':splits=['sber']+['x-'+k for k in ['ru','es','de','ar','zh']]
    else:raise KeyError(folder)
    assert all(Path(path).exists() for path in files.values())
    collected={}
    for split in splits:
        prefix='data/'+folder
        rows,values,strings,_=evaluate_run(prefix,tag,split,files,save=False)
        if 'greedy' in strings:
            from controls import content_hit
            lang=lang_of(split)
            v=np.array([[float(content_hit(ans,row,lang))] for row,ans in zip(rows,strings['greedy'])])
            values['contains']=v
        collected[split]=save_trace(tag+'-'+key,split,rows,values)
    if 'nq' in collected:collected['both']=joined(collected['nq'],collected['nqs'])
    sums=[];pairs=[]
    for split,item in collected.items():
        sums+=summary(item)
        g=item['groups'];a=item['metrics'];b={k:np.asarray(v) for k,v in a.items()}
        for name in files:
            for base in ('greedy','constrained','contains','distil'):
                if base in a:
                    target={name:b[name][:,:b[base].shape[1]],base:b[base]}
                    pairs+=one_pair(name,base,tag,split,target,g)
    key=tag+'-'+folder+'-'+key
    dump_csv('results/qa-'+key+'.csv',sums);dump_csv('results/qa-pairs-'+key+'.csv',pairs)
    print('done',key,flush=True)
if __name__=='__main__':run(folder=sys.argv[1])
