"""Exploratory text estimates for the precommitted scale-invariant score and the prior address."""
from impulse_once_text import *
def writeall(rows):write(rows,OUT/'weighted_summary.csv')
@t.inference_mode()
def ablate(tag):
    root=OUT/tag
    info=json.loads((root/'weighted.json').read_text())
    evalinfo=json.loads((root/'eval.json').read_text())
    cases={key:Edit(**{k:item[k] for k in ('j','row','col','before','after')}) for key,item in info['proposal'].items() if item}
    first=cases.pop('raw')
    assert first==Edit(**json.loads((root/'once.json').read_text())['choice'])
    todo={k:e for k,e in cases.items() if e!=first}
    if todo:
        m=Full(tag)
        data,source=streams(m)
        assert source==evalinfo['source']
    pack={};records=[]
    for split in ('noise','wiki'):
        with np.load(root/f'{split}.npz') as raw:
            names=raw['methods'].tolist();ref={name:score for name,score in zip(names,raw['scores'])}
        with np.load(root/'once-text.npz') as prev:base=prev[split]
        trial={}
        if todo:
            ids=data[split];assert digest(ids)==evalinfo['ids'][split]
            vals=[]
            for start in range(0,len(ids),4):
                u=ids[start:start+4];h=m.enter(u)
                rows={'teacher':m.roll(h,m.L)[-1]}
                for key,e in todo.items():rows[key]=m.roll(h,m.k,e)[-1]
                vals.append(scores(m,u,rows))
            rep=np.concatenate(vals,1)
            assert np.allclose(rep[0],ref['teacher'],atol=.0002),np.abs(rep[0]-ref['teacher']).max()
            trial=dict(zip(todo,rep[1:]))
        w=np.random.default_rng(34927).multinomial(len(base),np.full(len(base),1/len(base)),size=20000)/len(base)
        for key,e in cases.items():
            short=trial[key] if key in trial else base
            pack[split+'_'+key]=short
            means=short.mean(1,dtype=float)*np.array([1.,1.,100.,100.])
            for comp,v0 in [('ordinary',ref['ordinary']),('one_pass',base),('advance',ref['advance'])]:
                other=v0.mean(1,dtype=float)*np.array([1.,1.,100.,100.])
                gain=(other-means)*np.array([1.,1.,-1.,-1.])
                lo,hi=np.percentile(w@gain,[2.5,97.5],axis=0)
                for j,metric in enumerate(evalinfo['metrics']):
                    records.append(dict(model=tag,split=split,method=key,comparison=comp,metric=metric,
                                        value=means[:,j].mean(),gain=gain[:,j].mean(),lo=lo[j],hi=hi[j]))
            print(tag,split,key,'metrics',means.mean(0),flush=True)
    np.savez_compressed(root/'weighted-text.npz',**pack)
    return records

if __name__=='__main__':
    rows=[]
    for tag in MODELS:
        rows.extend(ablate(tag))
        writeall(rows)

