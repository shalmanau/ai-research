"""Causal document-level fourth-pass choice for the existing IFM3 responses."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
import json,csv,hashlib,sys

HERE=Path(__file__).resolve().parent
SPLITS=('books','wiki','news','wiki_bos')
SEED=731160
PREFIX=8
N=50000
V=250624
THRESH=.5*np.log(V)
EPS=.001


def save(name,items):
    with (HERE/f"confirm-gate-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0]);w.writeheader();w.writerows(items)


def entropy(one,scaled,c):
    return (scaled-c*one)/(1.-c)


def unit():
    rng=np.random.default_rng(1160)
    for k in (3,15,97,512):
        x=rng.normal(size=(6,37,k))*3
        z=x-np.logaddexp.reduce(x,axis=-1,keepdims=True)
        for c in (.8,1.3,.9920572924613951):
            yc=c*z-np.logaddexp.reduce(c*z,axis=-1,keepdims=True)
            correct=np.log(np.exp(z*c).sum(2))/(1.-c)
            # All possible target IDs must imply the identical decision.
            explicit=entropy(-z,-yc,c)
            assert np.max(abs(explicit-correct[:,:,None]))<1.e-10
    print("entropy independent of every target in 12 generated tables")


def analyze(folder):
    manifest=(folder/'sha256.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest()=="e7173e15fe454a3d2a9f9f6761da427c2227729ab615ad77d57a8e592b3e6a82"
    for filename,h in json.loads(manifest).items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==h
    info=json.loads((folder/'run.json').read_text())
    c=json.loads((folder/'temperature.json').read_text())['H2']['inv']
    assert 0.<c<1. and abs(c-0.9920572924613951)<1.e-12
    radius=(1.+c)*EPS/(1.-c)
    print("c",c,"threshold",THRESH,"sensitivity",radius)
    rng=np.random.default_rng(SEED)
    summary=[];docs=[];intervals=[]
    for group in SPLITS:
        with np.load(folder/f"{group}.npz",allow_pickle=False) as ff:
            names=ff["methods"].tolist();x=ff["stats"].astype("d")
            assert ff["channels"].tolist()==['agree_full','next_correct','next_nll_nats','kl_full_to_candidate']
            assert info["data"][group]["ids_sha"]==str(ff["ids_sha"])
        n,width=info["data"][group]["shape"]
        a,b,full,temp=[x[names.index(k)] for k in ('H2','H2at4','full4','H2_T')]
        assert a.shape==(n,width-5-int(group=='wiki_bos'),4)
        vals=entropy(a[:,:PREFIX,2],temp[:,:PREFIX,2],c)
        assert np.isfinite(vals).all() and vals.min()>=-radius and vals.max()<=np.log(V)+radius
        early=vals.mean(1)
        nll=a[:,:PREFIX,2].mean(1)
        reward=a[:,PREFIX:,2].mean(1)-b[:,PREFIX:,2].mean(1)
        choice=early>THRESH
        lexical=nll>THRESH
        ambig=abs(early-THRESH)<=radius
        oracle=reward>0
        for j in range(n):
            docs.append(dict(group=group,index=j,Hc=early[j],nll=nll[j],early_min=vals[j].min(),early_max=vals[j].max(),
                    entropy=int(choice[j]),uncertain=int(ambig[j]),history=int(lexical[j]),best=int(oracle[j]),
                    suffix_nll_gain=reward[j],suffix_kl_gain=(a[j,PREFIX:,3]-b[j,PREFIX:,3]).mean()))
        weight=rng.multinomial(n,[1/n]*n,N)/n
        aavg=a.mean(1);bavg=b.mean(1);favg=full.mean(1)
        base=aavg.mean(0)
        def record(key,row,cost,selected=None):
            avg=row.mean(0)
            item=dict(group=group,method=key,n=n,targets=a.shape[0]*a.shape[1],prefix=PREFIX,
                 continue_count="",continued_and_helped="",continued_and_hurt="",missing="",ambiguous="",
                 expected_random_share="",agree=100.*avg[0],accuracy=100.*avg[1],nll=avg[2],kl=avg[3],
                 saved=1.-cost/(4.*width),gain_nll=base[2]-avg[2],gain_accuracy=100.*(avg[1]-base[1]),
                 gain_kl=base[3]-avg[3],gain_vs_random="")
            if selected is not None:
                rate=selected.mean()
                f=min(1.,rate*width/(width-2.))
                count=selected.sum()
                item.update(continue_count=count,continued_and_helped=int((selected&oracle).sum()),
                            continued_and_hurt=int((selected&~oracle).sum()),missing=int((~selected&oracle).sum()),
                            ambiguous=int(ambig.sum()) if key=='entropy' else '',expected_random_share=f,
                            gain_vs_random=base[2]+f*(favg[:,2].mean()-base[2])-avg[2])
                frac=weight@selected
                freq=np.minimum(1.,frac*width/(width-2.))
                gain=aavg[:,2]-row[:,2]
                for label,mean,samp in (
                    ('saved',item["saved"],1.-(3*width+2+width*frac)/(4*width)),
                    ('nll_gain',item["gain_nll"],weight@gain),
                    ('accuracy_gain',item["gain_accuracy"],weight@(100.*(row[:,1]-aavg[:,1]))),
                    ('kl_gain',item["gain_kl"],weight@(aavg[:,3]-row[:,3])),
                    ('vs_random',item["gain_vs_random"],weight@gain+freq*(weight@(favg[:,2]-aavg[:,2])))):
                    lo,hi=np.quantile(samp,[.025,.975])
                    intervals.append(dict(group=group,method=key,metric=label,mean=mean,lo=lo,hi=hi))
            summary.append(item)
        record("full4",favg,4*width)
        record("H2",aavg,3*width+2)
        record("H2at4",bavg,4*width+2)
        for key,selected in (('entropy',choice),('history',lexical),('oracle_suffix',oracle),
                ('entropy_worst',np.where(ambig,~oracle,choice))):
            out=a.copy()
            out[selected,PREFIX:]=b[selected,PREFIX:]
            assert np.array_equal(a[:,:PREFIX],out[:,:PREFIX])
            record(key,out.mean(1),3*width+2+width*selected.mean(),selected)
        print(group,[(r['method'],r['continue_count'],r['continued_and_helped'],round(r['nll'],4),
                        round(r['accuracy'],2),round(r['saved'],4)) for r in summary if r['group']==group],flush=True)
    save('means',summary);save('documents',docs);save('intervals',intervals)


if __name__=="__main__":
    unit()
    analyze(Path(sys.argv[1]))
