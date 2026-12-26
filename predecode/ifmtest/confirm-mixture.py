"""Sequentially disable an optional last recurrent pass. Uses only verified IFM3 outputs."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import numpy as np
import sys,json,csv,hashlib,itertools

HERE=Path(__file__).resolve().parent
SPLITS=('books','wiki','news','wiki_bos')
THRESHOLDS=(100,10,1000,10000,np.inf)
ERR=.001
L2=np.log(2.)


def save(name,items):
    with (HERE/f"confirm-mixture-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        w=csv.DictWriter(out,fieldnames=items[0]);w.writeheader();w.writerows(items)


def first_stop(traj,thr):
    crossing=traj<=-np.log(thr)
    return np.where(crossing.any(1),crossing.argmax(1)+1,traj.shape[1])


def decide(n_p,n_q,thr):
    """Past observations alone set active and branch weights for the current response."""
    t=np.arange(n_p.shape[1])
    s=np.cumsum(n_p-n_q,axis=1)
    stop=first_stop(s,thr)
    active=t[None,:]<stop[:,None]
    before=np.column_stack([np.zeros(len(s)),s[:,:-1]])
    wp=np.where(active,-np.logaddexp(0.,before),0.)
    wq=np.where(active,-np.logaddexp(0.,-before),-np.inf)
    mix=-np.logaddexp(wp-n_p,wq-n_q)
    end=s[np.arange(len(s)),stop-1]
    direct=n_p.sum(1)+L2-np.logaddexp(0.,end)
    assert np.max(abs(mix.sum(1)-direct))<1.e-7
    assert np.all(direct<=n_p.sum(1)+L2+1.e-7)
    reach=stop==len(t)
    assert np.all(direct[reach]<=n_q[reach].sum(1)+L2+1.e-7)
    assert np.max(abs(np.exp(wp)+np.exp(wq)-1.))<1.e-8
    return dict(stop=stop,active=active,chooseQ=active&(before>0.),wp=wp,wq=wq,
                mix=mix,trajectory=s,final=end,early=first_stop(s-2*ERR*(t+1),thr),
                late=first_stop(s+2*ERR*(t+1),thr))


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
            for thr in THRESHOLDS:
                ans=decide(*p,thr)
                assert abs(np.exp(-ans['mix'].sum(1)).sum()-1.)<1.e-11
                stopped=(ans['trajectory']<=-np.log(thr)).any(1)
                assert np.exp(-p[1].sum(1))[stopped].sum()<=1./thr+1.e-10
                # A switch count can only depend on the previously sampled path.
                for i in range(h):
                    mask=ans["active"][:,i].reshape(-1,v**(h-i))
                    assert np.all(mask==mask[:,:1])
                # Perturbations bounded by ERR lie within first and last possible stop.
                altered=p+rng.uniform(-ERR,ERR,p.shape)
                stop=decide(*altered,thr)['stop']
                assert np.all((ans['early']<=stop)&(stop<=ans['late']))
                count+=1;cases+=n
    print("verified exact binary/ternary/quinary prefix trees",count,"paths",cases,flush=True)


def costs(cfg):
    d=cfg['model_dim'];u=cfg['head_dim']*cfg['num_kv_heads'];f=cfg['ffn_hidden_dim']
    r=cfg['num_layers'];v=cfg['vocab_size']
    assert (d,u,f,r,v)==(1536,384,4352,28,250624)
    def block(n):
        return r*((2*d*d+2*d*u+3*d*f)*n+d*n*(n+1))
    # Singleton head-start forward omits Q,K as in the actual implementation.
    return block,r*(d*u+d*d+3*d*f),v*d


def main(folder):
    manifest=(folder/'sha256.json').read_bytes()
    assert hashlib.sha256(manifest).hexdigest()=="e7173e15fe454a3d2a9f9f6761da427c2227729ab615ad77d57a8e592b3e6a82"
    for filename,h in json.loads(manifest).items():
        assert hashlib.sha256((folder/filename).read_bytes()).hexdigest()==h
    info=json.loads((folder/'run.json').read_text())
    block,single,out=costs(json.loads((folder/'model.json').read_text())['config'])
    rng=np.random.default_rng(731161)
    summary=[];docs=[];intervals=[]
    for group in SPLITS:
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
        for threshold in THRESHOLDS:
            y=decide(a[:,:,2],b[:,:,2],threshold)
            active=y["active"];stop=y["stop"]
            answer=y["mix"].mean(1)
            hard=np.where(y['chooseQ'][:,:,None],b,a)
            hard_n=hard[:,:,2].mean(1)
            low=np.where(active,(a[:,:,1]*b[:,:,1]),a[:,:,1])
            high=np.where(active,1.-a[:,:,0]*b[:,:,0]*(1.-full[:,:,1]),a[:,:,1])
            assert np.all(low<=high)
            klbound=np.minimum(np.exp(y["wp"])*a[:,:,3]+np.exp(y["wq"])*b[:,:,3],
                     np.minimum(a[:,:,3]-y["wp"],b[:,:,3]-y["wq"]))
            q=stop+offset
            calls=3*L+2+q
            mac=mac3+block(q)+stop*out
            savecalls=1.-calls/(4.*L);savemac=1.-mac/fullmac
            use=stop<m
            winner=base_n<deep_n
            fraction=min(1.,q.mean()/(L-2))
            fractionmac=min(1.,(mac.mean()-mac3)/(fullmac-mac3))
            cost_random=base_n+fraction*(teacher-base_n)
            cm_random=base_n+fractionmac*(teacher-base_n)
            item=dict(group=group,threshold=threshold,n=n,score_per_doc=m,processed=L,
                  skipped=int(use.sum()),stopped_helpful=int((use&winner).sum()),
                  stopped_unhelpful=int((use&~winner).sum()),missed=int((~use&winner).sum()),
                  ambiguous_time=int((y["early"]!=y["late"]).sum()),
                  ambiguous_switch=int(((y["early"]<m)!=(y["late"]<m)).sum()),
                  no_saving=int((calls>=4*L).sum()),no_mac_saving=int((mac>=fullmac).sum()),
                  r_mean=stop.mean(),r_median=float(np.median(stop)),r_min=stop.min(),r_max=stop.max(),
                  saved_calls=savecalls.mean(),saved_mac=savemac.mean(),
                  H2_nll=base_n.mean(),H2at4_nll=deep_n.mean(),teacher_nll=teacher.mean(),mix_nll=answer.mean(),
                  mix_gap=(answer-teacher).mean(),mix_kl_upper=klbound.mean(),mix_acc_lo=100.*low.mean(),
                  mix_acc_hi=100.*high.mean(),hard_nll=hard_n.mean(),hard_acc=100.*hard[:,:,1].mean(),
                  hard_kl=hard[:,:,3].mean(),hard_agree=100.*hard[:,:,0].mean(),
                  random_rate=fraction,random_nll=cost_random.mean(),random_mac_rate=fractionmac,
                  random_mac_nll=cm_random.mean(),max_regret_P=((answer-base_n)*m).max())
            summary.append(item)
            print(group,threshold,'stops',item['skipped'],'wrong',item['stopped_unhelpful'],
                 'NLL',round(float(item['mix_nll']),5),'hard',round(float(item['hard_nll']),5),
                 'acc',round(float(item['hard_acc']),2),'saved',round(float(item['saved_calls']),4),
                 'MAC',round(float(item['saved_mac']),4),flush=True)
            for i in range(n):
                docs.append(dict(group=group,threshold=threshold,index=i,stop=stop[i],earliest=y['early'][i],
                    latest=y['late'][i],log_ratio=y['final'][i],P_nll=base_n[i],Q_nll=deep_n[i],
                    teacher_nll=teacher[i],mix_nll=answer[i],hard_nll=hard_n[i],hard_accuracy=100.*hard[i,:,1].mean(),
                    saved_calls=savecalls[i],saved_mac=savemac[i],benefit=(base_n[i]-answer[i])))
            if threshold==100:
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
