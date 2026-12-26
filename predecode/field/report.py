"""Cross-check saved predictions, then resample whole people within the two validation folds."""
from pathlib import Path
import numpy as np,csv,itertools
def table(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(folds=(1,2),net='base',seed=3107):
    per={}
    for i in folds:
        records=list(csv.DictReader(open(f'results/field_eval_{net}_{i}_{seed}.csv')))
        files={}
        for r in records:
            name=r['method'];s=r['scenario'];j=int(r['person'])
            bn=int(r['bn']);key=(s,j)
            if key not in files:files[key]=np.load(f'reports/field/field-{net}-{i}-{seed}-{j}-{s}.npz')
            z=files[key];p=z['changed_p']
            y=z['truth'];v=z[name+('_bn' if bn else '')+'_y'];pi=z[name+'_pi']
            assert len(y)==int(r['windows'])==len(v)
            assert int((y==v).sum())==int(r['correct'])
            assert int((p[pi]==np.arange(9)).sum())==int(r['sensors'])
            per.setdefault((s,name,bn),{})[j]=(i,float((y==v).mean())*100,len(y),int((y==v).sum()),float(r['macrof1']),int(r['sensors']))
        for z in files.values():z.close()
    return per
def indices(people,reps):
    rng=np.random.default_rng(81471)
    ix=[np.where(np.asarray(people)==f)[0] for f in sorted(set(people))]
    return np.concatenate([rng.choice(I,(reps,len(I)),replace=True) for I in ix],axis=1)
def interval(values,ix):
    lo,hi=np.quantile(values[ix].mean(1),[.025,.975])
    return round(lo,4),round(hi,4)
def summarize(records,note='confirm'):
    methods=[];paired=[]
    for (s,key,bn),rows in sorted(records.items()):
        data=np.asarray([rows[j] for j in sorted(rows)])
        folds,acc,n,right,f1,sensors=data.T
        idx=indices(folds,50000)
        low,high=interval(acc,idx)
        methods.append(dict(samples=note,scenario=s,method=key,bn=bn,subjects=len(acc),windows=int(n.sum()),correct=int(right.sum()),
          accuracy=round(acc.mean(),5),low=low,high=high,pooled=round(100*right.sum()/n.sum(),5),
          mean_f1=round(f1.mean(),5),sensors=int(sensors.sum()),all9=int((sensors==9).sum()),min=round(acc.min(),4),max=round(acc.max(),4)))
        if not bn and key in ('joint1','local','qcont'):
            for ctrl in ['raw','q24','qcont','local','joint1','svc','trees','trees-q24','joint2','initfix1','only-local1','graph1']:
                if (s,ctrl,0) not in records or ctrl==key:continue
                match=records[s,ctrl,0]
                delta=acc-np.array([match[j][1] for j in sorted(rows)])
                low,high=interval(delta,idx)
                # Exact random-sign reference. Descriptive only because the training sets overlap.
                signs=np.array(list(itertools.product([-1,1],repeat=len(delta))))
                prob=float(np.mean(abs(signs@delta)>=abs(delta.sum())-1.e-9))
                paired.append(dict(samples=note,scenario=s,method=key,control=ctrl,subjects=len(acc),
                    difference=round(delta.mean(),5),low=low,high=high,reference_p=round(prob,6),
                    wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum())))
    table('results/field_methods_'+note+'.csv',methods)
    table('results/field_pairs_'+note+'.csv',paired)
    for r in methods:
        if not r['bn'] and r['method'] in ('raw','q24','qcont','local','joint1','joint2','svc','trees'):
            print(r['scenario'],r['method'],round(r['accuracy'],2),r['sensors'],r['all9'],r['windows'],flush=True)
    return methods,paired
if __name__=='__main__':summarize(read())
