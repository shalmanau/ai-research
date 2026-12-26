"""Post-hoc sensitivity of the common-slope control in BD inverse.
Include the originally out-of-range levels only in descriptive diagnostics.
"""
from pathlib import Path
import numpy as np
import sys
from check_bd_two import DATA,HERE,BASE,LEVELS,POS,TEST,anchor,median,write
from check_bd_inverse import round_step


def slope():
    with np.load(DATA,allow_pickle=False) as archive:
        assert archive["levels"].tolist()==list(LEVELS)
        g,r=[archive[k].astype("d")[POS][:,[3,5],:4] for k in ("g","norm")]
        A4,A6=np.median(g*r,axis=-1).T
    return .25*(A4[1]-A4[0])/(.5*(A4-A6).mean())


def main(folder):
    beta=slope()
    print("formula",beta,"inverse",1/beta)
    rows=[]
    for tag in ["news","tiny","squad","test","calibration"]:
        with np.load(folder/(tag+".npz"),allow_pickle=False) as doc:
            w=doc["values"].astype("d")
            k=doc["steps"].astype("d")
            kl=doc["stats"][...,3].mean((2,3),dtype="d")
        assert np.array_equal(k,np.arange(6,15))
        i0=w.tolist().index(BASE)
        best=k[np.argmin(kl,axis=1)]
        print("levels",tag,len(w),list(zip(w.tolist(),best.tolist())))
        for method,b in [("common",beta),("width",1./24.),("zero",0.)]:
            pred=round_step(10.+b*(w-BASE))
            for part,mask in [("original",np.abs(w)<=24.),("outside",np.abs(w)>24.)]:
                mask=mask&(w!=BASE)
                if not mask.sum(): continue
                print(tag,part,method,"MAE",np.mean(abs(pred-best)[mask]),"exact",int((mask&(pred==best)).sum()),"n",mask.sum())
        for i,z in enumerate(w):
            if z==BASE: continue
            j=int(np.argmin(kl[i]))
            if j>0 and j<8:
                a,b,c=kl[i,j-1:j+2]
                y=best[i]+.5*(a-c)/(a+c-2*b)
            else:
                y=best[i]
            rows.append(dict(group=tag,w=z,in_original=int(abs(z)<=24),argmin=best[i],parabolic=y,
                       common=10.+beta*(z-BASE),width=10.+(z-BASE)/24.,
                       KL_min=kl[i,j],KL10=kl[i,4]))
        if tag in ["news","tiny","squad"]:
            for sign in (-1,1):
                i=w.tolist().index(sign*24.)
                j=4+sign
                A=kl[i0,j];C=kl[i,4];B=.5*(kl[i,j]-A-C)
                print("direction",tag,"sign",sign,"A,B,C",-B/A,-B/C,B**2/(A*C),"KL",A,B,C)
    write(HERE/"bd-control.csv",rows)
    # Exact interval of slopes producing the same rounded predictions on the main design.
    w=np.array([-24.,-19.375,-12.,6.,24.])
    y=round_step(10.+beta*(w-BASE))-10.
    left=(y-.5)/(w-BASE)
    right=(y+.5)/(w-BASE)
    print("same predictions",y.tolist(),"range",np.minimum(left,right).max(),np.maximum(left,right).min())


if __name__=="__main__":
    main(Path(sys.argv[1]))
