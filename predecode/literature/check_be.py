"""Independent decomposition of the balanced two-name and single-name binding experiments."""
from pathlib import Path
import numpy as np
import ast,sys,json,hashlib,csv
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ORDER=np.array([1.,1.,-1.,-1.])
QUERY=np.array([1.,-1.,1.,-1.])
SIGNED=ORDER*QUERY
DESIGN=np.array([np.ones(4),ORDER,QUERY,SIGNED])
FIELDS=("offset","order","query","binding")
REFERENCE="raw@8"
EDIT="az@8"


def write(name,items):
    with (HERE/name).open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0])
        w.writeheader();w.writerows(items)


def digest(x):return hashlib.sha256(x).hexdigest()


def independent():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ROOT/"cache/native/LoopLM-Llama3Arch-2x10-Muon/tokenizer.json"))
    values={}
    for item in ast.parse((ROOT/"native/binding.py").read_text()).body:
        if not isinstance(item,ast.Assign):continue
        name=item.targets[0].id
        if name in ("SOLO","DUAL"):values[name]=ast.literal_eval(item.value)
        if name in ("N1","A1","N2","A2"):values[name]=ast.literal_eval(item.value.func.value).split()
    def encode(s):return tok.encode(s,add_special_tokens=False).ids
    def code(v):
        [j]=encode(" "+v)
        assert tok.decode([j])==" "+v
        return j
    banks=[[code(x) for x in values[key]] for key in ("N1","N2")]
    assert len(set(banks[0]+banks[1]))==56
    rows=[]
    for group,bank in enumerate(banks):
        names=values["N"+str(group+1)];roles=values["A"+str(group+1)]
        assert len(names)==28 and len(roles)==12
        for ri,r in enumerate(roles):
            s=roles[(ri+5)%12]
            for j,u in enumerate(names):
                alt=(j+14)%28;v=names[alt]
                templates=[("demo",0,0,"The name of my {r} is {u}. My {r} is called")] if not group else (
                    [("single",f,0,p) for f,p in enumerate(values["SOLO"])]+
                    [("dual",f,q,p) for f,p in enumerate(values["DUAL"]) for q in (0,1)])
                for kind,f,h,tpl in templates:
                    a=[r,s][h]
                    prompt=tpl.format(r=r,s=s,u=u,v=v,a=a,rc=r.capitalize(),sc=s.capitalize(),ac=a.capitalize())
                    seq=encode(prompt)
                    idx=[j,alt][h]
                    goal=bank[idx]
                    other=bank[[alt,j][h]]
                    assert encode(prompt+" "+names[idx])==seq+[goal]
                    shown=[k for k in seq if k in bank]
                    assert shown==([bank[j],bank[alt]] if kind=="dual" else [bank[j]])
                    rows.append(dict(group=group,role=ri,name=j,query=h,frame=f,kind=kind,idx=idx,
                                goal=goal,alt=other,n=len(seq),ids=seq))
    message=dict(names=banks,rows=rows)
    raw=json.dumps(message,sort_keys=True,separators=(",",":")).encode()
    assert len(set(tuple(r["ids"]) for r in rows))==len(rows)==4368
    print("verified independent bindings",digest(raw))
    return message,raw


def square(rows):
    # All choices ordered by first role, template, unordered name pair.
    ids={(r["role"],r["frame"],r["name"],r["query"]):i for i,r in enumerate(rows) if r["kind"]=="dual"}
    assert len(ids)==2688
    groups=[(role,f,a) for role in range(12) for f in range(4) for a in range(14)]
    indices=np.array([[ids[(r,f,j,h)] for j in (a,a+14) for h in (0,1)] for r,f,a in groups])
    assert len(np.unique(indices))==2688
    for (_,f,a),s in zip(groups,indices):
        target=[rows[j]["idx"] for j in s]
        assert target==[a,a+14,a+14,a]
        assert len(set(rows[j]["goal"] for j in s))==2
        # Both requested roles share all tokens until the last role choice.
        for i,j in (s[:2],s[2:]):
            p,q=[rows[k]["ids"] for k in (i,j)]
            assert p!=q
            cp=next(k for k in range(min(len(p),len(q))) if p[k]!=q[k])
            assert cp>max(p.index(rows[i]["goal"]),p.index(rows[j]["goal"]))
        for i,j in (s[::2],s[1::2]):
            p,q=[rows[k]["ids"] for k in (i,j)]
            assert len(p)==len(q) and sum(x!=y for x,y in zip(p,q))==2
    return np.array(groups),indices


def metrics(values,indices,bank,y,tok):
    # values are full rows with a 28-logit suffix. y has names as indices.
    whole=values[indices]
    names=whole[...,6:]
    yy=y[indices]
    wanted=np.take_along_axis(names,yy[...,None],-1)[...,0]
    other=np.take_along_axis(names,((yy+14)%28)[...,None],-1)[...,0]
    comb=np.logaddexp(wanted,other)
    total=np.logaddexp.reduce(names,axis=-1)
    U=whole[...,2]
    pair=comb-wanted
    priority=total-comb
    scope=U-(total-wanted)
    assert min(pair.min(),priority.min(),scope.min())>=-1.e-4
    np.testing.assert_allclose(U,pair+priority+scope,atol=2.e-8)
    # Strictly unique winners. Full rank saved as 1 plus count of larger logits.
    unique=np.sum(names>=wanted[...,None],axis=-1)==1
    win=whole[...,0]==tok[indices]
    assert np.all(~win|(whole[...,1]==1))
    choice=(wanted>other)
    assert np.all(~unique|choice)
    assert np.all(~win|(wanted>=names.max(-1)))
    p=names.std(-1)
    diff=(wanted-other)*SIGNED
    unit=diff/np.where(p>0,p,1.)
    a=diff@DESIGN.T/4
    b=unit@DESIGN.T/4
    np.testing.assert_allclose(a@DESIGN,diff,atol=1.e-11)
    np.testing.assert_allclose(b@DESIGN,unit,atol=1.e-11)
    np.testing.assert_allclose(a[:,3],(wanted-other).mean(1),atol=1.e-11)
    removed=(a[:,:3]@DESIGN[:3])*SIGNED
    assert np.all(np.min(removed,axis=1)<=1.e-10)
    ablated=np.logaddexp(0.,-removed)
    assert ablated.mean(1).min()>=np.log(2)-1.e-10
    # Positive margins in all four cells cannot result from additive pre-RMS
    # states with arbitrary positive per-cell renormalization.
    exact=choice.all(1)
    strict=(wanted-other).min(1)
    assert np.all(exact==(strict>0))
    return dict(nll=U.mean(1),choose=pair.mean(1),mention=priority.mean(1),names=scope.mean(1),
        pair=choice.mean(1),list=unique.mean(1),free=win.mean(1),pair4=exact,list4=unique.all(1),free4=win.all(1),
        tie2=(wanted==other).mean(1),top1_ambiguous=(win&~unique).mean(1),binding=a[:,3],unit_binding=b[:,3],
        ablated=ablated.mean(1),minimum=strict,
        **{"abs_"+name:abs(a[:,j]) for j,name in enumerate(FIELDS)},
        **{"rms2_"+name:a[:,j]**2 for j,name in enumerate(FIELDS)})


def single(values,indices,y,tok):
    whole=values[indices]
    yy=y[indices]
    names=whole[...,6:]
    wanted=np.take_along_axis(names,yy[...,None],-1)[...,0]
    total=np.logaddexp.reduce(names,axis=-1)
    U=whole[...,2]
    choose=total-wanted;scope=U-choose
    assert min(choose.min(),scope.min())>=-1.e-4
    unique=np.sum(names>=wanted[...,None],axis=-1)==1
    win=whole[...,0]==tok[indices]
    return dict(nll=U,choose=choose,names=scope,list=unique,free=win)


def synthetic():
    # 300 randomized squares with positive and negative binding directions.
    rng=np.random.default_rng(59174)
    n=300
    coef=rng.normal(size=(n,4))
    coef[:4]=np.array([[0,0,0,1],[0,0,0,-1],[0,1,0,0],[2,1,0,0]])
    z=coef@DESIGN
    target=np.broadcast_to([0,14,14,0],(n,4)).ravel()
    ids=np.arange(4*n).reshape(n,4)
    X=np.zeros((4*n,34));names=X[:,6:]
    names[:]=-10.
    names[:,0]=z.ravel()/2;names[:,14]=-z.ravel()/2
    X[:,0]=np.argmax(names,1)
    X[:,1]=(X[:,0]!=target)+1
    X[:,2]=np.logaddexp.reduce(names,1)-names[np.arange(4*n),target]+.31
    test=metrics(X,ids,None,target,target)
    np.testing.assert_allclose(test["binding"],coef[:,3],atol=1.e-10)
    np.testing.assert_allclose(test["names"],.31,atol=1.e-10)
    assert np.array_equal(test["pair4"][:4],[1,0,0,0])
    Y=X.copy()
    Y[:,6:]*=rng.uniform(.5,2.,(4*n,1))
    Y[:,6:]+=rng.uniform(-1.,1.,(4*n,1))
    Y[:,2]=np.logaddexp.reduce(Y[:,6:],1)-Y[np.arange(4*n),target+6]+.18
    scaled=metrics(Y,ids,None,target,target)
    np.testing.assert_allclose(scaled["unit_binding"],test["unit_binding"],atol=1.e-10)
    print("synthetic 300 squares and 300 arbitrary-temperature checks passed")


def evaluate(folder,info,raw,groups,indices):
    assert (folder/"bindings.json").read_bytes()==raw
    source=folder/"scored.npz"
    print("scores SHA",digest(source.read_bytes()))
    with np.load(source,allow_pickle=False) as archive:
        vals=archive["stats"].astype("d")
        labels=archive["methods"].tolist()
    assert len(set(labels))==len(labels)==24 and vals.shape==(24,4368,34)
    assert np.isfinite(vals).all() and (vals[:,:,2]>=0).all() and vals[:,:,3].min()>-2.e-5
    assert np.all(vals[:,:,5]==vals[labels.index("raw@10"),:,0][None,:])
    assert np.max(abs(vals[labels.index("raw@10"),:,3]))<2.e-5
    rows=info["rows"]
    y=np.array([r["idx"] for r in rows]);tok=np.array([r["goal"] for r in rows])
    ix=np.array([i for i,r in enumerate(rows) if r["kind"]=="single"])
    frames=np.array([r["frame"] for r in rows])[ix]
    slices=[];singles=[];contrasts=[]
    for kind in ("single","dual"):
        results={}
        for label,s in zip(labels,vals):
            if kind=="dual":
                d=metrics(s,indices,info["names"][1],y,tok)
                f=groups[:,1]
            else:
                d=single(s,ix,y,tok)
                f=frames
            for frame in (-1,0,1,2,3):
                mask=np.ones(len(f),bool) if frame==-1 else f==frame
                assert mask.sum()==(672 if kind=="dual" else 1344)//(1 if frame==-1 else 4)
                row=dict(method=label,frame=frame,n=int(mask.sum()),**{k:x[mask].mean() for k,x in d.items()})
                if kind=="dual":slices.append(row)
                else:singles.append(row)
            results[label]=d
        base=results[REFERENCE]
        for label,d in results.items():
            for frame in (-1,0,1,2,3):
                mask=np.ones(len(f),bool) if frame==-1 else f==frame
                for metric,x in d.items():
                    a=base[metric][mask].astype("d");b=x[mask].astype("d")
                    gain=(a-b) if metric in ("choose","mention","names","nll","ablated") else (b-a)
                    contrasts.append(dict(task=kind,method=label,frame=frame,metric=metric,average=gain.mean(),
                                improved=int((gain>0).sum()),worse=int((gain<0).sum()),same=int((gain==0).sum())))
        if kind=="dual":
            for label in ("raw@8","raw@9","raw@10","early@8","az@8","feedback@8"):
                d=results[label]
                print("order",label,"nll/choose/mention/names/pair/pair4/list/free/free4/binding/unit/ablated",
                       *(round(float(d[k].mean()),5) for k in ("nll","choose","mention","names","pair","pair4",
                                                 "list","free","free4","binding","unit_binding","ablated")))
            d=results[EDIT]
            gain=lambda k:float((base[k].astype("d")-d[k].astype("d")).mean())
            total=gain("nll")
            main=(total>0 and gain("choose")>total/2 and -gain("pair4")>=.03 and -gain("unit_binding")>0)
            print("primary",main,"total/choose/mention/names/pair4/unit",total,gain("choose"),
                   gain("mention"),gain("names"),-gain("pair4"),-gain("unit_binding"))
            print("maximum fraction tied in listed names at full top1",
                   max(x["top1_ambiguous"].mean() for x in results.values()))
    write("be-single.csv",singles);write("be-dual.csv",slices);write("be-contrasts.csv",contrasts)


if __name__=="__main__":
    synthetic()
    obj,raw=independent()
    groups,indices=square(obj["rows"])
    print("dual groups",len(groups),"row pair checks",len(indices)*4)
    if len(sys.argv)>1:evaluate(Path(sys.argv[1]),obj,raw,groups,indices)
