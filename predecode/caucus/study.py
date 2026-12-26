"""Paired efficiency frontier. Weights and answer labels are never inputs to a stopping rule."""
from pathlib import Path
import csv,sys
import numpy as np
from caucus.traces import Corpus,MATH
from caucus.rules import Trial,FIELDS
EST=('w4/partial-1','w4/partial-repeat','w4/partial-2')
REF=('w1/first','w4/first','w4/first3-settled','w4/first4-majority','w4/first4-settled','w4/simultaneous-majority')
def save(p,rows):
    with open(p,'w') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def run(part):
    scores=[];origin=[];diags=[];ids=None;keys=None
    tags=MATH if part!='transfer' else ('gpqa',)
    for tag in tags:
        ds=Corpus(tag,part)
        ms={}
        for w in (1,2,3,4):
            race=Trial(ds.batch(w));ms.update(race.run())
        if ids is None:ids=ds.ids;keys=list(ms)
        assert ids==ds.ids and keys==list(ms)
        print(part,tag,ds.n,len(ms),'conflicts',ds.conflicts,flush=True)
        for k in (3,4):np.testing.assert_equal(ms[f'w4/first{k}-settled'][:,0],ms[f'w4/first{k}-majority'][:,0])
        assert all(m.shape==(ds.n,len(FIELDS)) and np.isfinite(m).all() for m in ms.values())
        scores.append(np.stack(list(ms.values())))
        cm=ds.truncated.astype(bool);y=ds.y[:,-1];base=ds.original
        for cond,mask in [('all',np.ones_like(cm)),('cut',cm),('complete',~cm)]:
            if mask.any():
                origin.append(dict(model=tag,part=part,condition=cond,n=mask.sum(),published=base[mask].mean(),
                                   forced=y[mask].mean(),different=(base[mask]!=y[mask]).mean(),num_missing=int((~np.isfinite(base[mask])).sum())))
        diags.append(np.column_stack(list(race.diag.values())))
    target=Path(f'results/bu-{part}')
    save(target.with_name(target.name+'-endpoints.csv'),origin)
    np.savez_compressed(target,stats=np.stack(scores),tags=tags,qid=ids,split=ds.splits,methods=keys,fields=FIELDS,
                        diagnostics=np.stack(diags),diagnostic_fields=list(race.diag))
    review(part)
def hull(names,xx,yy):
    # Upper concave envelope of accessible randomized policies.
    ordered=sorted([(float(a),float(b),str(n)) for n,a,b in zip(names,xx,yy)
                   if not n.startswith(('w4/partial','w4/oracle','w4/placebo'))],key=lambda t:(t[0],-t[1],t[2]))
    h=[]
    for p in ordered:
        if h and h[-1][1]>=p[1]:continue
        while len(h)>1:
            a,b=h[-2:]
            if (b[1]-a[1])*(p[0]-b[0])>(p[1]-b[1])*(b[0]-a[0]):break
            h.pop()
        h.append(p)
    return h
def comparison(h,x,y):
    a,b,_=zip(*h)
    gain=y-np.interp(x,a,b)
    # Minimum conventional cost at at least candidate's accuracy + 1 pt.
    # Also report cheapest baseline already meeting/exceeding candidate at no accuracy loss.
    p=np.interp(y,b,a,right=np.inf)
    q=np.interp(y+.01,b,a,right=np.inf)
    return gain,p,q
def costs(t,tax=16):return t[...,1]+tax*t[...,3]+t[...,4]
def review(part):
    path=f'results/bu-{part}'
    with np.load(path+'.npz') as raw:
        x=raw['stats'];keys=raw['methods'].tolist();tags=raw['tags'].tolist()
        d=raw['diagnostics']
        diag=[dict(tag=k,**dict(zip(raw['diagnostic_fields'].tolist(),r))) for k,r in zip(tags,d.mean(1))]
    save(path+'-diag.csv',diag)
    out=[];front=[]
    for i,tag in enumerate(tags+(['macro'] if len(tags)>1 else [])):
        raw=(x[i] if tag!='macro' else x.mean(0)).mean(1)
        for tax in (0,16,64):
            c=costs(raw,tax);y=raw[:,0];h=hull(keys,c,y)
            for a,b,n in h:front.append(dict(tag=tag,tax=tax,name=n,tokens=a,acc=b))
            if tax==16:print(tag,'frontier',[(q,round(a),round(b*100,2)) for a,b,q in h if a>11200],flush=True)
            for k,rec,price,acc in zip(keys,raw,c,y):
                gain,p,q=comparison(h,price,acc)
                out.append(dict(tag=tag,tax=tax,name=k,accuracy=acc,tokens=price,gain_pp=gain*100,
                                same_acc_cost=p,plus1pp_cost=q,**dict(zip(FIELDS[1:],rec[1:]))))
                if tax==16 and (k in EST or (tag=='macro' and k in REF+('w4/oracle-first-or-three',))):
                    print(k,round(100*acc,2),round(price),'gain',round(100*gain,2),'price0,1',round(p,1),round(q,1),flush=True)
    save(path+'-frontier.csv',front)
    save(path+'-all.csv',out)
if __name__=='__main__':
    part=sys.argv[1]
    if '--review' in sys.argv:review(part)
    else:run(part)
