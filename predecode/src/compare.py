"""Reproducible item-level evaluation. The exported compact file contains IDs and metrics."""
import numpy as np,sys,json,collections,gzip,csv,hashlib,time
from pathlib import Path
from score import *
from probe import prepare,examples,restore,predict,decode,render,fit,store_net
def simple(p,r):
    return p.strip()
def clean(p,r):
    # Method given extra leniency. Main raw-generation EM is always retained.
    p=p.strip().strip('"“”')
    p=re.sub(r'^(?:(?:the )?answer(?: is)?\s*[:：]?\s+|ответ\s*[:：]?\s+)','',p,flags=re.I)
    return p.split('\n')[0].strip()
def group(r,split):
    if split in ['test','learn','dev'] and r.get('title'):return r['title']
    if split in ('nq','nqs'):return hashlib.sha256(' '.join(r['question'].casefold().split()).encode()).hexdigest()[:16]
    return hashlib.sha256(r['context'].encode()).hexdigest()[:10]
def trace(rows,answers,split):
    lang=lang_of(split)
    y=[]
    for r,p in zip(rows,answers):
        em,f=score_prediction(p,r,lang)
        y.append([int(em),round(f,6)])
    return np.asarray(y)
def load_generation(path,rows):
    data=json.load(gzip.open(path))
    assert len(rows)<=len(data)
    for r,z in zip(rows,data):
        assert str(r['id'])==str(z[0])
    return [z[1] for z in data[:len(rows)]]
def interval(delta,groups,n=5000,seed=1093):
    _,idx=np.unique(groups,return_inverse=True)
    s=np.bincount(idx,weights=np.asarray(delta).astype(float))
    c=np.bincount(idx)
    rng=np.random.default_rng(seed)
    values=[]
    for j in range(0,n,160):
        pick=rng.integers(len(c),size=(min(160,n-j),len(c)))
        values.extend(s[pick].sum(1)/c[pick].sum(1))
    return np.quantile(values,[.025,.975])
def one_pair(test,control,key0,key1,y,groups):
    ta=y[test];co=y[control]
    out=[]
    for i,metric in enumerate(['EM','F1'][:ta.shape[1]]):
        delta=ta[:,i]-co[:,i]
        ci=interval(delta,groups)
        out.append(dict(model=key0,split=key1,metric=metric,method=test,baseline=control,n=len(ta),clusters=len(set(groups)),
                        score=ta[:,i].mean()*100,baseline_score=co[:,i].mean()*100,delta=delta.mean()*100,lower=ci[0]*100,upper=ci[1]*100,
                        gains=int((delta>0).sum()),losses=int((delta<0).sum())))
    return out
def dump_csv(file,rows):
    if not rows:return
    with open(file,'w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:writer.writerow({k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def save_trace(tag,split,rows,methods):
    item=dict(model=tag,split=split,id=[r['id'] for r in rows],groups=[group(r,split) for r in rows],
              metrics={method:y.tolist() for method,y in methods.items()})
    with gzip.open('reports/'+tag+'-'+split+'.json.gz','wt') as f:json.dump(item,f,ensure_ascii=False)
    return item
def read_trace(tag,split):
    return json.load(gzip.open('reports/'+tag+'-'+split+'.json.gz'))
def summary(item):
    rows=[]
    for method,scores in item['metrics'].items():
        y=np.array(scores)
        rows.append(dict(model=item['model'],split=item['split'],method=method,n=len(y),EM=y[:,0].mean()*100,
                         F1=(y[:,1].mean()*100 if y.shape[1]>1 else '')))
    return rows
def joined(a,b):
    assert a['id']==b['id'] and a['groups']==b['groups']
    return dict(model=a['model'],split='both',id=a['id'],groups=a['groups'],
                metrics={k:(np.asarray(v)[:,0:1]*np.asarray(b['metrics'][k])[:,0:1]).tolist() for k,v in a['metrics'].items() if k in b['metrics']})
def evaluate_run(root,tag,split,weights,base=None,cut=None,sp='data/specialist',save=True):
    base=Path(base or root)
    raw=Path(root)/(tag+'-'+split+'.json.gz')
    n=len(json.load(gzip.open(raw)))
    rows=examples(split,n)[:cut]
    traces={}; strings={}; raw_metrics={}
    for mode in ('greedy','constrained','free','few','cad'):
        p=base/(tag+'-'+split+'-'+mode+'.json.gz')
        if not p.exists():continue
        txt=load_generation(p,rows)
        strings[mode]=txt
        traces[mode]=trace(rows,txt,split)
        if mode=='greedy':
            traces['clean']=trace(rows,[clean(s,r) for s,r in zip(txt,rows)],split)
    p=Path(sp)/('db-'+split+'-extract.json.gz')
    if p.exists():
        strings['distil']=load_generation(p,rows)
        traces['distil']=trace(rows,strings['distil'],split)
    lastmode=None;items=None
    for name,file in weights.items():
        nets=[restore(z) for z in (file if isinstance(file,list) else [file])]
        mode=nets[0][1]
        if mode!=lastmode:
            if mode in ('lex','lexlm'):
                from controls import lexrows
                items=lexrows(prepare(root,tag,split,'lm')[:cut],mode)
            else:items=prepare(root,tag,split,mode)[:cut]
            lastmode=mode
        scores=[predict(net,items) for net,_ in nets]
        merged=[np.mean(v,0) for v in zip(*scores)]
        spans=[decode(s,limit=32) for s in merged]
        txt=[render(item,a,b) for item,(a,b) in zip(items,spans)]
        strings[name]=txt
        traces[name]=trace(rows,txt,split)
        raw_metrics[name]=(spans,merged)
    if save:save_trace(tag,split,rows,traces)
    print(tag,split,len(rows),{k:(np.mean(q,0)*100).round(2).tolist() for k,q in traces.items()},flush=True)
    return rows,traces,strings,raw_metrics
