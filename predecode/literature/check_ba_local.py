"""Exact local amplitude decomposition on already saved, unperturbed trajectories."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"reports/native/marker"
FILES=("noise","validation","train","blank")
INTERVALS=[(3,8),(1,10)]+[(s,s) for s in range(1,11)]


def rows(name):
    file=SOURCE/(name+".npz")
    sha=hashlib.sha256(file.read_bytes()).hexdigest()
    with np.load(file,allow_pickle=False) as doc:
        data={k:doc[k].astype("d") for k in ("open","gate","channel","size","relative","weight")}
    assert all(v.shape==(10,2,128) and np.isfinite(v).all() for v in data.values())
    change=json.loads((SOURCE/"weight.json").read_text())
    delta=change["after"]-change["before"]
    assert delta==-24.49609375
    assert (data["size"]>0).all()
    np.testing.assert_allclose(delta*data["open"]*data["channel"],data["weight"],atol=1.e-30,rtol=1.e-6)
    for begin,end in INTERVALS:
        segment=slice(begin-1,end)
        g,x,z,r=[data[k][segment].reshape(-1,128) for k in ("gate","channel","size","relative")]
        real=data["open"][segment].reshape(-1,128)
        exact=g*np.exp(-np.logaddexp(0.,-g))
        np.testing.assert_allclose(real,exact,rtol=2.e-6,atol=1.e-35)
        relu=np.maximum(g,0.)
        with np.errstate(divide="ignore",invalid="ignore"):
            la=(np.log(abs(g))-np.logaddexp(0.,-g))/np.log(10.)
            lx=np.log10(abs(x))
            lz=-np.log10(z)
            def diff(y):
                return y[:,:1]-y[:,1:]
            total=diff(la+lx+lz)
            passed=np.isfinite(total)
            A,B,C=[diff(y)[passed] for y in (la,lx,lz)]
            T=total[passed]
            np.testing.assert_allclose(A+B+C,T,atol=1.e-11,rtol=1.e-11)
            observed=diff(np.log10(r))
            pair_ok=passed&np.isfinite(observed)
            err=abs(total[pair_ok]-observed[pair_ok])
        assert len(err) and err.max()<1.e-4
        record=dict(data=name,start=begin,end=end,frames=len(g),pairs=len(T),excluded_exact=int((~passed).sum()),
            excluded_observed=int((~pair_ok).sum()),arithmetic_error=err.max(),log10_total=T.mean(),
            log10_gate=A.mean(),log10_channel=B.mean(),log10_size=C.mean(),log10_without_gate=(B+C).mean(),
            log10_p01=np.quantile(T,.01),log10_med=np.median(T),log10_min=T.min(),threshold=int(
            T.mean()>4 and (B+C).mean()<=0),sha256=sha)
        for label,idx in (("first",slice(1)),("others",slice(1,None)),("all",slice(None))):
            a=g[:,idx];u=x[:,idx];s=z[:,idx]
            original=exact[:,idx]*u
            altered=relu[:,idx]*u
            norm=lambda y:np.linalg.norm(y.ravel())
            rel=lambda a,b:norm(a)/norm(b) if norm(b)>0 else None
            values=dict(n=a.size,positive=int((a>0).sum()),gate_min=a.min(),gate_max=a.max(),gate_q50=np.median(a),
                    relative_q50=np.median(r[:,idx]),relative_max=r[:,idx].max(),relative_rms=np.mean(r[:,idx]**2)**.5,
                    relu_err=rel(altered-original,original),relu_norm_err=rel((altered-original)/s,original/s))
            for key,v in values.items():record[label+"_"+key]=v
        yield record


if __name__=="__main__":
    results=[row for name in FILES for row in rows(name)]
    with (HERE/"ba-local.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for item in results:
        if item["start"]==item["end"]:continue
        print(*(item[k] for k in ("data","start","end","threshold","first_positive","first_n","others_positive","others_n")),
              *(f"{item[k]:.6g}" for k in ("log10_gate","log10_channel","log10_size","log10_total","log10_min",
              "first_gate_min","others_gate_max","all_relu_err","all_relu_norm_err","others_relu_norm_err")))
    print("worst log identity mismatch",max(row["arithmetic_error"] for row in results))
