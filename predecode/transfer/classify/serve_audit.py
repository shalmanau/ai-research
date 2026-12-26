"""Re-estimate predictions and paired uncertainty by disjoint input groups and fixed training seeds."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,csv,json
import numpy as np
from energy import write,OUT
mode='basic' if '--basic' in sys.argv else 'serve'
seeds=(173,821)
def load(task,frame,kind):
    methods=None;seedwise=[];dur=[];items=None
    for s in seeds:
        with np.load(OUT/f'{mode}-{task}-{frame}-{kind}-{s}.npz') as z:
            p=z['probabilities'].astype(float);labels=z['labels'].astype(int)
            names=z['methods'].tolist();cost=dict(zip(z['time_names'].tolist(),z['cpu_ms']))
            if methods is not None:assert methods==names and np.array_equal(items,z['rows'])
            methods=names;items=z['rows']
            assert len(items)==(1531 if task=='svhn' else 588)
            assert np.unique(items).size==17*len(items)
            assert p.shape==(len(methods),len(items),10) and np.isfinite(p).all()
            assert np.allclose(p.sum(2),1.,atol=1.e-6)
            if frame=='pixel' and mode=='serve':
                i=np.arange(len(labels))
                full=z['D4answers'].astype(float)
                for key,field in [('dp_info','D4mutual'),('dp_entropy','D4confidence')]:
                    chosen=full[i,z[field].argmax(1)]
                    assert np.array_equal(chosen,p[methods.index(key)])
                assert np.allclose(full.mean(1),p[methods.index('dp_ensemble')],atol=1.e-6)
            truth=p[:,np.arange(len(labels)),labels]
            pred=p.argmax(2)
            outputs=np.stack([100.*(pred==labels),100.*(pred==pred[methods.index('original')]),-np.log(truth.clip(min=1e-30))],-1)
            seedwise.append(outputs)
            for name,v in cost.items():
                dur.append(dict(task=task,frame=frame,kind=kind,seed=s,method=name,groups=len(items),
                                cpu_ms=float(v),per_group_ms=float(v)/len(items)))
    return methods,np.stack(seedwise),dur
def summarize():
    rng=np.random.default_rng(411316)
    rows=[];effects=[];dur=[]
    for task in ('cifar','svhn','fashion'):
        for frame in ('pixel','patch'):
            for kind in (('mse','cnn') if task=='cifar' else ('mse',)):
                names,x,dt=load(task,frame,kind);dur.extend(dt)
                n=x.shape[2];values=x.mean(0)
                data=values.transpose(1,0,2).reshape(n,-1)
                samples=[]
                for _ in range(10):
                    W=rng.multinomial(n,np.full(n,1/n),size=1000)/n
                    samples.append((W@data).reshape(len(W),len(names),3))
                draws=np.concatenate(samples)
                def summarize_pair(row,y,v,raw):
                    lo,hi=np.percentile(v,[2.5,97.5],axis=0)
                    for j,key in enumerate(('accuracy','agreement','nll')):
                        row[key]=y[:,j].mean();row[key+'_lo']=lo[j];row[key+'_hi']=hi[j]
                    for i,s in enumerate(seeds):row['acc_'+str(s)]=raw[i,:,0].mean()
                    return row
                for i,key in enumerate(names):
                    base=dict(task=task,frame=frame,model=kind,groups=n)
                    row=summarize_pair(dict(**base,method=key),values[i],draws[:,i],x[:,i])
                    rows.append(row)
                    if key in ('unadjusted','directed','lda-low','dp-position','dp-directed','dp_info','dp_entropy','dp_ensemble','original'):
                        print(task,frame,kind,key,round(row['accuracy'],2),round(row['agreement'],2))
                    if not key.startswith('dp') and key!='directed':continue
                    for target in ('unadjusted','original','directed','lda-low','regular','dp','dp-position','open-dp-position'):
                        if target not in names or key==target:continue
                        j=names.index(target)
                        effects.append(summarize_pair(dict(**base,left=key,right=target),
                            values[i]-values[j],draws[:,i]-draws[:,j],x[:,i]-x[:,j]))
    write(rows,mode+'_means.csv');write(effects,mode+'_effects.csv');write(dur,mode+'_cost.csv')
    print('verified',len(rows),'means',len(effects),'effects')
if __name__=='__main__':summarize()
