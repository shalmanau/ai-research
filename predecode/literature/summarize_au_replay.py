"""Document-cluster bootstrap for the temperature-robust lower bounds."""
import numpy as np
from check_au_hull import HERE,solve
from pathlib import Path
import csv
import hashlib

SEED=40447
REPS=20000
TOLERANCE=1.e-6
THETA=np.log([1.1,2.])


def write(name,items):
    with (HERE/name).open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0])
        w.writeheader();w.writerows(items)


def threshold(x):
    return (x[...,None]>THETA+TOLERANCE)


def report(g,mask,counts,area):
    a,b,u,p=solve(g.reshape(-1,4,4).astype("d"))
    a,b,u=a.reshape(mask.shape),b.reshape(mask.shape),u.reshape(mask.shape)
    width=float((u-b).max())
    assert width<1.e-4 and np.isfinite(a).all() and np.isfinite(b).all()
    result={"view":area,"n":int(mask.sum()),"max_gap":width,
         "median_A":float(np.median(a[mask])),"median_B":float(np.median(b[mask])),
         "median_ratio":float(np.median(b[mask&(a>0)]/a[mask&(a>0)]))}
    detail=[]
    for i in range(len(mask)):
        sel=mask[i]
        detail.append(dict(index=i,view=area,n=int(sel.sum()),median_A=np.median(a[i,sel]),median_B=np.median(b[i,sel]),
                 rate11=threshold(b[i,sel])[:,0].mean(),rate2=threshold(b[i,sel])[:,1].mean()))
    for key,score in (("A",a),("B",b)):
        numerator=(mask[...,None]&threshold(score)).sum(1)
        denominator=mask.sum(1)
        hist=(counts@numerator)/(counts@denominator)[:,None]
        for j,label in enumerate(("11","2")):
            tag=key+"_"+label
            low,high=np.quantile(hist[:,j],[.0125,.9875])
            result[tag]=float(numerator[:,j].sum()/denominator.sum())
            result[tag+"_lo"]=float(low)
            result[tag+"_hi"]=float(high)
    print(area,result)
    return result,detail


def main():
    source=HERE/"au-projective.npz"
    print("source SHA",hashlib.sha256(source.read_bytes()).hexdigest())
    with np.load(source,allow_pickle=False) as doc:
        scores=doc["stats"]
        assert scores.shape==(24,95,5,4)
        mask=-np.expm1(-scores[:,:,-1,2])>=.01
        counts=np.random.default_rng(SEED).multinomial(24,[1./24]*24,size=REPS)
        rows=[];details=[]
        for area in ("odds","before","after"):
            data,parts=report(doc[area],mask,counts,area)
            rows.append(data);details.extend(parts)
        print("predeclared threshold",rows[0]["B_11"]>=.25)
    write("au-projective-results.csv",rows)
    write("au-projective-books.csv",details)


if __name__=="__main__":main()
