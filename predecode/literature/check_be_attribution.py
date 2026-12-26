"""Exact bookkeeping for four counterbalanced comparison coefficients, not a causal model edit."""
from pathlib import Path
import itertools,sys,math,json
import numpy as np
from check_be import SIGNED,DESIGN,FIELDS,EDIT,REFERENCE,write,digest,square


def fit(cells):
    assert cells.ndim==2 and cells.shape[1]==4
    beta=cells@DESIGN.T/4
    np.testing.assert_allclose(beta@DESIGN,cells,atol=1.e-10)
    return beta


def evaluate(b):
    margin=(b@DESIGN)*SIGNED
    mean=margin.mean(1)
    assert np.allclose(b[:,3],mean)
    pair=np.logaddexp(0.,-margin).mean(1)
    floor=np.logaddexp(0.,-b[:,3])
    J=pair-floor
    bound=np.sum(b[:,:3]**2,axis=1)/8
    assert np.all(J>=-1.e-9) and np.all(J<=bound+1.e-9)
    exact=(margin.min(1)>0).astype("d")
    return dict(nll=pair,minimum=floor,jensen=J,upper=bound,strict=exact)


def hybrid(b,a):
    assert b.shape==a.shape
    scores={}
    for mask in range(16):
        choice=(mask&(1<<np.arange(4)))>0
        scores[mask]=evaluate(np.where(choice,a,b))
    # Average contributions over all 24 permutations and verify by equivalent subset formula.
    avg=np.zeros_like(b)
    for order in itertools.permutations(range(4)):
        end=0
        for bit in order:
            new=end+(1<<bit)
            avg[:,bit]+=(scores[end]["nll"]-scores[new]["nll"])/24
            end=new
        assert end==15
    solution=np.zeros_like(b)
    for mask in range(15):
        for bit in range(4):
            if (mask>>bit)&1:continue
            w=1/(4*math.comb(3,mask.bit_count()))
            solution[:,bit]+=w*(scores[mask]["nll"]-scores[mask+(1<<bit)]["nll"])
    np.testing.assert_allclose(avg,solution,atol=1.e-10)
    np.testing.assert_allclose(avg.sum(1),scores[0]["nll"]-scores[15]["nll"],atol=1.e-10)
    return scores,avg


def analyze(folder):
    raw=(folder/"bindings.json").read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests["rows"])
    saved=folder/"scored.npz"
    print("SHA",digest(saved.read_bytes()))
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc["stats"]
        labels=doc["methods"].tolist()
    assert scores.shape==(24,4368,34) and np.isfinite(scores).all()
    key=np.broadcast_to(groups[:,2,None,None],(*index.shape,1))
    records=[];steps=[]
    for mode in ("raw","unit"):
        def coefficients(i):
            z=scores[i,index][:,:,6:].astype("d")
            gap=(np.take_along_axis(z,key,-1)-np.take_along_axis(z,key+14,-1))[...,0]
            scale=z.std(axis=-1)
            if mode=="unit":gap=gap/np.where(scale>0,scale,1.)
            return fit(gap)
        base=coefficients(labels.index(REFERENCE))
        for i,label in enumerate(labels):
            target=coefficients(i)
            vals,avg=hybrid(base,target)
            for f in (-1,0,1,2,3):
                q=np.ones(len(index),bool) if f<0 else groups[:,1]==f
                mean=lambda x:x[q].mean()
                for mask,name in [(0,"source"),(8,"interaction"),(7,"other"),(15,"target")]:
                    rec=dict(mode=mode,method=label,frame=f,hybrid=name,n=int(q.sum()),
                             **{k:mean(x) for k,x in vals[mask].items()})
                    records.append(rec)
                row=dict(mode=mode,method=label,frame=f,n=int(q.sum()),
                     total=mean(vals[0]["nll"]-vals[15]["nll"]),
                     floor=mean(vals[0]["minimum"]-vals[15]["minimum"]),
                     jensen=mean(vals[0]["jensen"]-vals[15]["jensen"]),
                     **{k:mean(avg[:,j]) for j,k in enumerate(FIELDS)})
                steps.append(row)
                if f==-1 and label==EDIT:
                    print(mode,label,"gain",row)
                    print("strict",[(rec["hybrid"],round(float(rec["strict"]),6)) for rec in records[-4:]])
    write("be-shapley.csv",steps)
    write("be-hybrid.csv",records)


if __name__=="__main__":
    rng=np.random.default_rng(108614)
    for n in (1,100,672):
        z=rng.normal(size=(n,4))*3
        a=rng.normal(size=(n,4))*2
        y,w=hybrid(z,a)
        _,same=hybrid(z,z)
        assert np.max(abs(same))==0
        for j in range(4):
            alt=z.copy();alt[:,j]=a[:,j]
            _,change=hybrid(z,alt)
            assert np.max(abs(change[:,np.arange(4)!=j]))==0
    print("tested 773 squares with identical, single-component and full changes")
    if len(sys.argv)>1:analyze(Path(sys.argv[1]))
