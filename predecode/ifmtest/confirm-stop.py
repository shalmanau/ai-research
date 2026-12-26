"""Two-sided posterior boundary on precomputed recurrent-depth next-token likelihoods."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
import sys,json,csv,hashlib,itertools,runpy

HERE=Path(__file__).resolve().parent
COST=runpy.run_path(str(HERE/"confirm-mixture.py"))["costs"]
SETS=('books','wiki','news','wiki_bos')
ERR=.001
L2=np.log(2.)


def save(name,items):
    with (HERE/f"confirm-stop-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0]);w.writeheader();w.writerows(items)


def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,mask.shape[1])


def choose(np_,nq,bits):
    t=np.arange(np_.shape[1]);idx=np.arange(len(np_))
    s=np.cumsum(np_-nq,axis=1)
    crossed=abs(s)>=bits*L2
    when=first(crossed)
    end=s[idx,when-1]
    pick_q=end>0
    mixing=t[None,:]<when[:,None]
    before=np.column_stack([np.zeros(len(s)),s[:,:-1]])
    wp=np.where(mixing,-np.logaddexp(0.,before),np.where(pick_q[:,None],-np.inf,0.))
    wq=np.where(mixing,-np.logaddexp(0.,-before),np.where(pick_q[:,None],0.,-np.inf))
    mix=-np.logaddexp(wp-np_,wq-nq)
    unrestricted=L2-np.logaddexp(-np_.sum(1),-nq.sum(1))
    direct=np.minimum(np_.sum(1),nq.sum(1))+L2-np.logaddexp(0.,-abs(end))
    flip=((s[:,-1]>0)!=pick_q)
    direct[flip]+=abs(s[flip,-1])
    assert np.max(abs(mix.sum(1)-direct))<1.e-7
    assert np.all(unrestricted-direct<=np.log1p(2.**(-bits))+1.e-7)
    assert np.max(abs(np.exp(wp)+np.exp(wq)-1.))<1.e-8
    return dict(stop=when,active=mixing,chooseQ=wq>wp,wp=wp,wq=wq,
              mix=mix,unrestricted=unrestricted,final=end,favorsQ=pick_q,flip=flip,
              early=first(abs(s)+2.*ERR*(t+1)>=bits*L2),late=first(abs(s)-2.*ERR*(t+1)>=bits*L2))


def tests():
    rng=np.random.default_rng(216099)
    count=0;cases=0
    for _ in range(10):
        for v,h in ((2,7),(3,5),(5,4)):
            seq=np.array(list(itertools.product(range(v),repeat=h)))
            n=len(seq)
            p=np.empty((2,n,h))
            for bank in p:
                for i in range(h):
                    x=rng.dirichlet(np.ones(v)*.35,v**i)
                    prefix=np.sum(seq[:,:i]*(v**np.arange(i))[None],axis=1)
                    bank[:,i]=-np.log(x[prefix,seq[:,i]])
                assert abs(np.exp(-bank.sum(1)).sum()-1.)<1.e-12
            for bits in (1,2,4,8,16,24,32,64):
                ans=choose(*p,bits)
                m=.5*np.exp(-p.sum(-1)).sum(0)
                r=np.exp(-ans['mix'].sum(1))
                assert abs(r.sum()-1.)<1.e-11 and np.all(m>0)
                assert abs(r-m).sum()/2.<=1./(1.+2.**bits)+1.e-11
                assert np.max(r/m)<=1.+2.**(-bits)+1.e-10
                assert np.max(abs(m-np.exp(-ans['unrestricted'])))<1.e-11
                for i in range(h):
                    val=ans["wp"][:,i].reshape(-1,v**(h-i))
                    assert np.all(val==val[:,:1])
                perturbed=p+rng.uniform(-ERR,ERR,p.shape)
                stop=choose(*perturbed,bits)['stop']
                assert np.all((ans['early']<=stop)&(stop<=ans['late']))
                count+=1;cases+=n
    print("verified exact binary/ternary/quinary prefix trees",count,"paths",cases,flush=True)


def main(folder):
    manifest=(folder/'sha256.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest()=="e7173e15fe454a3d2a9f9f6761da427c2227729ab615ad77d57a8e592b3e6a82"
    for filename,h in json.loads(manifest).items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==h
    info=json.loads((folder/'run.json').read_text())
    block,single,out=COST(json.loads((folder/'model.json').read_text())['config'])
    rng=np.random.default_rng(731162)
    summary=[];docs=[];intervals=[]
    for group in SETS:
        with np.load(folder/f"{group}.npz",allow_pickle=False) as ff:
            names=ff["methods"].tolist();x=ff["stats"].astype("d")
            assert ff["channels"].tolist()==['agree_full','next_correct','next_nll_nats','kl_full_to_candidate']
            assert info["data"][group]["ids_sha"]==str(ff["ids_sha"])
        n,width=info["data"][group]["shape"]
        a,b,full=[x[names.index(k)] for k in ('H2','H2at4','full4')]
        offset=4+int(group=='wiki_bos')
        m=a.shape[1];L=width-1
        assert m+offset==L and a.shape==(n,m,4)
        weight=rng.multinomial(n,[1/n]*n,50000)/n
        base_n=a[:,:,2].mean(1);deep_n=b[:,:,2].mean(1);teacher=full[:,:,2].mean(1)
        fullmac=4.*block(L)+m*out
        mac3=3.*block(L)+2.*single+m*out
        for bits in range(1,65):
            y=choose(a[:,:,2],b[:,:,2],bits)
            active=y["active"];stop=y["stop"]
            answer=y["mix"].mean(1)
            hard=np.where(y['chooseQ'][:,:,None],b,a)
            hard_n=hard[:,:,2].mean(1)
            low=np.where(active,(a[:,:,1]*b[:,:,1]),hard[:,:,1])
            high=np.where(active,1.-a[:,:,0]*b[:,:,0]*(1.-full[:,:,1]),hard[:,:,1])
            assert np.all(low<=high)
            klbound=np.minimum(np.exp(y["wp"])*a[:,:,3]+np.exp(y["wq"])*b[:,:,3],
                     np.minimum(a[:,:,3]-y["wp"],b[:,:,3]-y["wq"]))
            q=np.where(y['favorsQ'],L,stop+offset)
            calls=3*L+2+q
            mac=mac3+block(q)+stop*out
            savecalls=1.-calls/(4.*L);savemac=1.-mac/fullmac
            use=stop<m
            fraction=min(1.,q.mean()/(L-2))
            fractionmac=min(1.,(mac.mean()-mac3)/(fullmac-mac3))
            cost_random=base_n+fraction*(teacher-base_n)
            cm_random=base_n+fractionmac*(teacher-base_n)
            excess=answer-y['unrestricted']/m
            item=dict(group=group,bits=bits,n=n,score_per_doc=m,processed=L,
                  committed=int(use.sum()),committed_P=int((use&~y["favorsQ"]).sum()),
                  committed_Q=int((use&y["favorsQ"]).sum()),reversed=int(y['flip'].sum()),
                  ambiguous_time=int((y["early"]!=y["late"]).sum()),
                  no_saving=int((calls>=4*L).sum()),no_mac_saving=int((mac>=fullmac).sum()),
                  r_mean=stop.mean(),r_median=float(np.median(stop)),r_min=stop.min(),r_max=stop.max(),
                  saved_calls=savecalls.mean(),saved_mac=savemac.mean(),
                  H2_nll=base_n.mean(),H2at4_nll=deep_n.mean(),teacher_nll=teacher.mean(),mix_nll=answer.mean(),
                  mix_gap=(answer-teacher).mean(),mix_kl_upper=klbound.mean(),mix_acc_lo=100.*low.mean(),
                  mix_acc_hi=100.*high.mean(),hard_nll=hard_n.mean(),hard_acc=100.*hard[:,:,1].mean(),
                  hard_kl=hard[:,:,3].mean(),hard_agree=100.*hard[:,:,0].mean(),
                  random_rate=fraction,random_nll=cost_random.mean(),random_mac_rate=fractionmac,
                  random_mac_nll=cm_random.mean(),max_excess_unrestricted=excess.max(),mean_excess_unrestricted=excess.mean())
            summary.append(item)
            if bits in (2,4,8,16,24,32,48,64):
                print(group,bits,'wrong',item['reversed'],'NLL',round(float(item['mix_nll']),5),
                     'acc',round(float(item['hard_acc']),2),'saved',round(float(item['saved_calls']),4),
                     'MAC',round(float(item['saved_mac']),4),flush=True)
            if bits==32:
                for i in range(n):
                    docs.append(dict(group=group,bits=bits,index=i,stop=stop[i],earliest=y['early'][i],
                        latest=y['late'][i],log_ratio=y['final'][i],kept_Q=int(y['favorsQ'][i]),reversed=int(y['flip'][i]),
                        P_nll=base_n[i],Q_nll=deep_n[i],teacher_nll=teacher[i],mix_nll=answer[i],hard_nll=hard_n[i],
                        hard_accuracy=100.*hard[i,:,1].mean(),saved_calls=savecalls[i],saved_mac=savemac[i],
                        excess_unrestricted=excess[i],benefit=(base_n[i]-answer[i])))
                freq=np.minimum(1.,weight@q/(L-2))
                freqmac=np.minimum(1.,(weight@mac-mac3)/(fullmac-mac3))
                for key,point,draw in (
                    ('saved_calls',savecalls.mean(),weight@savecalls),
                    ('saved_mac',savemac.mean(),weight@savemac),
                    ('nll_vs_H2',(base_n-answer).mean(),weight@(base_n-answer)),
                    ('gap_to_teacher',(answer-teacher).mean(),weight@(answer-teacher)),
                    ('hard_gap_to_teacher',(hard_n-teacher).mean(),weight@(hard_n-teacher)),
                    ('hard_acc',item['hard_acc'],weight@(100.*hard[:,:,1].mean(1))),
                    ('gap_vs_random',(cost_random-answer).mean(),weight@(base_n-answer)+freq*(weight@(teacher-base_n))),
                    ('gap_vs_random_mac',(cm_random-answer).mean(),weight@(base_n-answer)+freqmac*(weight@(teacher-base_n)))):
                    lo,hi=np.quantile(draw,[.025,.975])
                    intervals.append(dict(group=group,metric=key,mean=point,lo=lo,hi=hi))
    save('means',summary);save('documents',docs);save('intervals',intervals)


if __name__=="__main__":
    tests()
    main(Path(sys.argv[1]))
