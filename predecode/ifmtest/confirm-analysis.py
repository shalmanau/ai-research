"""Verify the frozen IFM three-pass replication and recompute paired intervals from document scores.

Run as: python ifmtest/confirm-analysis.py data/ifmthree/ifm3_results
Use --self-test to exercise the verifier and estimators on synthetic fixtures only.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


HOME = Path(__file__).resolve().parent
PROJECT = HOME.parent
SCRIPT = PROJECT/"runs"/"ifmthree.py"
FIXED = {
    SCRIPT:"7f3ab71d4326501a556c639bd95503b49e19123720c96dd0099b6c1cef7ccac7",
    HOME/"confirm-plan.md":"1b21b290e2cf57b5c1add456971f4f45a0f9fa5564bca0f69a54fef0ae3d9867",
    HOME/"confirm-inputs.json":"3c51d07731da068bfb5350a4ee5e449041a60510c12d790d81070f38dcf3ee5c",
}
REV = "e87db19b5e9d5bc188ca2230e0299f260ba579ee"
SHARD = "8a91a2536b42f09d369cb087971d7ab141339b1739e6691845adeaa1d99711ab"
TOKEN = "e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944"
FAMILIES = ("wiki", "books", "news", "wiki_bos")
BATCH = dict(wiki=6, news=12, books=2, wiki_bos=6)
CHANNELS = ["agree_full","next_correct","next_nll_nats","kl_full_to_candidate"]
STATS = ["agree","accuracy","nll","kl"]
CORE = ["full4","raw3","last","H1","H2","H2at4","H3","raw3_T","H2_T"]
FULL = CORE + ["hiddenCD","next1","next7","last1","pos1","K","V"]
SHORT = FULL + ["pos1iso","pos3","radius","direction","foreign17"]
METHODS = dict(books=FULL,wiki=SHORT,news=SHORT,wiki_bos=CORE)
SLICES = [(4,62),(63,126),(127,254),(255,510)]
SEED = 671247
NBOOT = 50000
PRIMARY = [("raw3","nll"),("raw3","accuracy"),("raw3","kl"),("H1","nll"),("H2at4","nll")]


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(root):
    for path,digest in FIXED.items():
        require(sha(path)==digest,"frozen source changed "+str(path))
    manifest=read(root/"sha256.json")
    required=set(["summary.csv","checks.json","model.json","temperature.json","run.json","status.json"]+
                 [key+".npz" for key in FAMILIES])
    require(required==set(manifest),"incomplete manifest")
    for name,digest in manifest.items():
        require(sha(root/name)==digest,name+" checksum")
    run=read(root/"run.json")
    require(run["script_sha"]==FIXED[SCRIPT],"Kaggle source SHA")
    require(run["data"]==read(HOME/"confirm-inputs.json"),"sample metadata")
    require(run["channels"]==CHANNELS and run["tokenizer_sha"]==TOKEN,"tokenizer/channels")
    require(run["batch"]==BATCH,"batch schedule")
    require(run["seeds"]==dict(wiki=427903,news=427904,books=427905),"data seeds")
    model=read(root/"model.json")
    require(model["order"]==[0,28,4,0] and model["parameters"]==1496667648,"model")
    require(model["revision"]==REV and model["shard_sha"]==SHARD,"weights SHA")
    require(run["schedule"][:2]==[REV,SHARD] and run["schedule"][4:]==model["order"],"schedule")
    status=read(root/"status.json")
    require(status["ok"] and tuple(status["completed"])==FAMILIES,"incomplete job")
    temp=read(root/"temperature.json")
    require(set(temp)=={"raw3","H2"},"temperature")
    for val in temp.values():
        require(.01<val["inv"]<10 and abs(val["temp"]*val["inv"]-1)<1.e-10,"invalid inverse temperature")
        lo,hi=val["initial"]
        require(lo-.0001<=val["final"]<=hi+.0001,"nonmonotone calibration")
    with (root/"summary.csv").open("r",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    lookup={(row["split"],row["method"]):row for row in rows}
    require(len(rows)==len(lookup)==sum(len(v) for v in METHODS.values()),"summary length")
    print("manifest",sha(root/"sha256.json"),"verified files",len(manifest),"elapsed",status["elapsed"])
    print("temperature",temp)
    meta=read(root/"checks.json")
    groups={}
    for split in FAMILIES:
        checks=meta[split]
        ref=run["data"][split]
        b,t=ref["shape"];offset=ref["offset"]
        aud=checks["audit"]
        require([entry["begin"] for entry in aud]==list(range(0,b,BATCH[split])),split+" batching")
        expected={"trace","first_trace","unfused","unfused_H2"}
        if split!="wiki_bos":
            expected.update({"alias_native","alias_KV"})
        require(expected.issubset(aud[0]),"numerical controls missing")
        err=max([aud[0][field] for field in expected]+[ent["first_trace"] for ent in aud])
        require(err<.005 and max(ent["full_ce_err"] for ent in aud)<.0002,"runtime audit errors")
        shift=sum(ent["rows"]*ent["shuffle31"] for ent in aud)/b
        require(sum(ent["rows"] for ent in aud)==b and abs(shift-checks["shuffle31"])<1.e-8,"shuffle")
        with np.load(root/(split+".npz"),allow_pickle=False) as archive:
            for field in ("ids_sha","targets_sha","offset"):
                require(archive[field].item()==ref[field],split+" "+field)
            methods=archive["methods"].tolist()
            require(sorted(methods)==sorted(METHODS[split]),"unknown method")
            require(archive["channels"].tolist()==CHANNELS,split+" channels")
            v=archive["stats"].astype("d")
        require(v.shape==(len(methods),b,t-offset-1,4) and np.isfinite(v).all(),split+" shape")
        require(np.isin(v[...,:2],[0,1]).all() and (v[...,2]>=0).all() and v[...,3].min()>-.00015,"scores")
        scores={method:x for method,x in zip(methods,v)}
        teacher=scores["full4"]
        require((teacher[...,0]==1).all() and (teacher[...,3]==0).all(),"teacher mismatch")
        require(teacher[...,2].mean()<min(shift,math.log(250624)),"no predictive effect")
        for method,x in scores.items():
            row=lookup[split,method]
            require(int(row["documents"])==b and int(row["scored"])==b*(t-offset-1),"token count")
            recovered=x.mean((0,1))*[100,100,1,1]
            np.testing.assert_allclose(recovered,[float(row[field]) for field in STATS],atol=2.e-8,rtol=0.)
            require(not np.any((x[...,0]==1)&(x[...,1]!=teacher[...,1])),"inconsistent agreement")
            if method in ("raw3","H2"):
                np.testing.assert_array_equal(x[...,:2],scores[method+"_T"][...,:2])
        groups[split]=scores
        print(split,"rows",b,"targets",b*(t-offset-1),"methods",len(methods),
              "max numerical rel",err,"shuffled NLL",shift,"true",teacher[...,2].mean())
    return groups


def index_weights(count,seed,repeats):
    # Each row represents count independent document draws with replacement.
    rng=np.random.default_rng(seed)
    return rng.multinomial(count,[1./count]*count,size=repeats).astype("d")/count


def interval(samples,tail=.025):
    return [float(v) for v in np.quantile(samples,[tail,1.-tail],method="linear")]


def compare(x,weights,tail=.025):
    replicates=weights@x
    low,high=interval(replicates,tail)
    return dict(mean=float(x.mean()),lo=low,hi=high,
                wins=int((x>0).sum()),ties=int((x==0).sum()),count=len(x))


def fraction(num,den,weights):
    n,d=float(num.mean()),float(den.mean())
    wden=weights@den
    # A standard percentile interval requires a positive denominator in every resample.
    if d>0 and wden.min()>0:
        low,high=interval((weights@num)/wden)
    else:
        low=high=None
    return dict(fraction=n/d if d>0 else None,lo=low,hi=high,mean_num=n,mean_den=d,
                nonpositive=int((wden<=0).sum()))


def analyze(groups,out,repeats=NBOOT):
    require(set(groups)==set(FAMILIES),"incomplete tests")
    out.mkdir(exist_ok=True,parents=True)
    by_doc=[];arms=[];differences=[];primary=[];ratios=[];readers=[];bos=[]
    weights={name:index_weights(len(groups[name]["full4"]),SEED+j,repeats)
             for j,name in enumerate(("books","wiki","news","wiki_bos"))}
    def table(name,stats,begin,end,bs):
        a,b=begin,end
        segment={key:x[:,a:b,:].mean(1)*np.array([100.,100.,1.,1.]) for key,x in stats.items()}
        for key,x in segment.items():
            arms.append(dict(sample=name,method=key,documents=len(x),scored=len(x)*(end-begin),
                             **dict(zip(STATS,x.mean(0)))))
            for i,rec in enumerate(x):
                by_doc.append(dict(sample=name,method=key,index=i,**dict(zip(STATS,rec))))
        for treatment in ("H2","H2_T"):
            for rival in segment:
                if rival==treatment:continue
                for j,metric in enumerate(STATS):
                    change=(segment[treatment][:,j]-segment[rival][:,j])*(1 if j<2 else -1)
                    item=dict(sample=name,treatment=treatment,baseline=rival,metric=metric)
                    differences.append(dict(**item,**compare(change,bs)))
                    if treatment=="H2" and name=="books" and (rival,metric) in PRIMARY:
                        primary.append(dict(**item,**compare(change,bs,.05/(2*len(PRIMARY)))))
        for key in ("H2","H1","H3","V","K","pos1","raw3_T","H2_T","next7"):
            if key not in segment:continue
            for j,metric in enumerate(STATS[1:],1):
                sign=1 if j==1 else -1
                gain=sign*(segment[key][:,j]-segment["raw3"][:,j])
                den=sign*(segment["full4"][:,j]-segment["raw3"][:,j])
                ratios.append(dict(sample=name,method=key,reference="full4",metric=metric,
                                   **fraction(gain,den,bs)))
        if "K" in segment:
            for j,metric in enumerate(STATS[1:],1):
                sign=1 if j==1 else -1
                gains={k:sign*(segment[k][:,j]-segment["raw3"][:,j]) for k in ("K","V","H2")}
                all_gain=gains["H2"]
                interaction=all_gain-gains["K"]-gains["V"]
                for key in ("K","V"):
                    ratios.append(dict(sample=name,method=key,reference="H2",metric=metric,
                                       **fraction(gains[key],all_gain,bs)))
                for key,score in (("interaction",interaction),("K_split",gains["K"]+interaction/2),
                                  ("V_split",gains["V"]+interaction/2)):
                    readers.append(dict(sample=name,component=key,metric=metric,**compare(score,bs)))
        return segment
    segments={}
    for name in FAMILIES:
        duration=groups[name]["full4"].shape[1]
        segments[name]=table(name,groups[name],0,duration,weights[name])
        print(name)
        for key in ("full4","raw3","H1","H2","H2at4","H3","V","K","raw3_T","H2_T","next7","pos1"):
            if key in segments[name]:print(" ",key,segments[name][key].mean(0).round(6).tolist())
    for lo,hi in SLICES:
        table("books_"+str(lo)+"_"+str(hi),groups["books"],lo-4,hi-4+1,weights["books"])
    x=segments["wiki_bos"]
    y=segments["wiki"]
    m=len(x["raw3"])
    for j,key in enumerate(STATS):
        sign=1 if j<2 else -1
        for arm in CORE:
            effect=sign*(x[arm][:,j]-y[arm][:m,j])
            bos.append(dict(method=arm,metric=key,**compare(effect,weights["wiki_bos"])))
        did=sign*((x["H2"][:,j]-x["raw3"][:,j])-(y["H2"][:m,j]-y["raw3"][:m,j]))
        bos.append(dict(method="H2_gain_interaction",metric=key,**compare(did,weights["wiki_bos"])))
    require(len(primary)==5 and {(q["baseline"],q["metric"]) for q in primary}==set(PRIMARY),"primary counts")
    pri=next(item for item in ratios if item["sample"]=="books" and item["metric"]=="kl" and
             item["reference"]=="full4" and item["method"]=="H2")
    passes=pri["fraction"] is not None and pri["fraction"]>=.5 and all(q["lo"]>0 for q in primary)
    print("books prespecified family",SEED,repeats)
    for row in primary:print(row)
    print("books KL recovery",pri,"pass",passes)
    tables={"means":arms,"documents":by_doc,"contrasts":differences,"primary":primary,
            "fractions":ratios,"channels":readers,"bos":bos}
    for key,items in tables.items():
        write(out/("confirm-"+key+".csv"),items)
    return passes


def self_test():
    """Use fake scores in a temporary directory, including ties and a deliberate checksum failure."""
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        def save(key,obj):
            (tmp/(key+".json")).write_text(json.dumps(obj),encoding="utf-8")
        data=read(HOME/"confirm-inputs.json")
        save("run",dict(data=data,seeds=dict(wiki=427903,news=427904,books=427905),batch=BATCH,
                        channels=CHANNELS,script_sha=FIXED[SCRIPT],tokenizer_sha=TOKEN,
                        schedule=[REV,SHARD,None,None,0,28,4,0]))
        save("model",dict(order=[0,28,4,0],parameters=1496667648,revision=REV,shard_sha=SHARD))
        save("status",dict(ok=True,completed=FAMILIES,elapsed=0.))
        save("temperature",{name:dict(temp=1.,inv=1.,initial=[-1.,1.],final=0.) for name in ("raw3","H2")})
        rows=[];checks={}
        for name in FAMILIES:
            ref=data[name]
            b,t=ref["shape"];off=ref["offset"]
            batch=BATCH[name];methods=METHODS[name]
            checks[name]=dict(shuffle31=9.,audit=[dict(begin=j,rows=batch,trace=0.,first_trace=0.,unfused=0.,
                          unfused_H2=0.,full_ce_err=0.,alias_native=0.,alias_KV=0.,shuffle31=9.)
                          for j in range(0,b,batch)])
            vals=np.zeros((len(methods),b,t-off-1,4),dtype="<f4")
            for key,x in zip(methods,vals):
                x[...,2]=6.;x[...,3]=4.
                if key=="full4":
                    x[...,:2]=1.;x[...,2]=2.;x[...,3]=0.
                if key in ("H2","H2_T"):
                    x[...,:2]=1.;x[...,2]=3.+.01*np.arange(b)[:,None];x[...,3]=1.
                metrics=x.astype("d").mean((0,1))*[100,100,1,1]
                rows.append(dict(split=name,method=key,documents=b,scored=b*(t-off-1),**dict(zip(STATS,metrics))))
            np.savez(tmp/(name+".npz"),stats=vals,methods=np.array(methods),channels=np.array(CHANNELS),
                     offset=off,ids_sha=ref["ids_sha"],targets_sha=ref["targets_sha"])
        save("checks",checks);write(tmp/"summary.csv",rows)
        save("sha256",{p.name:sha(p) for p in tmp.iterdir()})
        groups=verify(tmp)
        require(analyze(groups,tmp/"checks",1000),"synthetic effect missing")
        for x in groups.values():
            x["H2"]=x["raw3"].copy()
        require(not analyze(groups,tmp/"checks",1000),"zero synthetic effect passed")
        (tmp/"wiki.npz").write_bytes(b"fixture")
        try:verify(tmp)
        except ValueError as ex:require("checksum" in str(ex),"wrong mismatch")
        else:raise AssertionError("corruption accepted")
    print("PASSED positive and negative synthetic tests; temporary data discarded")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",nargs="?",type=Path,default=PROJECT/"data"/"ifmthree"/"ifm3_results")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    groups=verify(args.root)
    reference=PROJECT/"data"/"ifmtwo"/"ifm_results"/"ouro"/"model.json"
    if reference.is_file():
        require(read(reference)==read(args.root/"model.json"),"model metadata mismatch vs ifmtwo")
        print("model metadata identical to ifmtwo")
    analyze(groups,HOME)


if __name__=="__main__":
    main()
