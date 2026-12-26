"""Independent downstream check. No challenge or reference answer enters the anonymous decoder."""
import sys,numpy as np,csv,json
from pathlib import Path
def save(tag,rows):
    if not rows:return
    with open('results/'+tag+'.csv','w') as f:
        d=csv.DictWriter(f,fieldnames=rows[0]);d.writeheader();d.writerows(rows)
def summary(path,quick=False):
    tag=path.stem
    with np.load(path) as a:d={k:v for k,v in a.items()}
    keys,labels,restricted=[list(map(str,d[k])) for k in ('methods','labels','conditional')]
    truth=d['answers']
    unique=np.sort(truth,axis=-1)
    bank=d['bank']
    m,n=len(keys),len(truth)
    assert truth.shape==(n,2) and (truth[:,0]!=truth[:,1]).all() and np.isin(truth,bank).all()
    assert n==(2 if quick else 672 if tag=='be' else 1000)
    assert len(set(keys))==m and len(set(labels))==25 and len(set(restricted))==12
    assert len(set(d['frames']))==(1 if quick and tag=='be' else 4 if tag=='be' else len(set(d['frames'])) if quick else 9)
    Y=d['metrics'].astype(float)
    assert Y.shape==(m,n,4,7) and np.isfinite(Y).all()
    top=Y[:,:,:,0].astype(int)
    rank=Y[:,:,:,1:3]
    losses=Y[:,:,:,3:5]
    logits=Y[:,:,:,5:]
    assert (top>=0).all() and (top<128256).all() and np.all(rank==rank.astype(int)) and rank.min()>=1
    assert abs(np.diff(logits+losses,axis=-1)).max()<1.e-4
    ids=truth[:,[0,1,1,0]]
    hit=(top==ids)
    ix=np.array([0,1,1,0])
    rows=np.arange(4)
    goal=losses[:,:,rows,ix]
    rank_goal=rank[:,:,rows,ix]
    assert np.all(rank_goal[hit]==1)
    width=logits[:,:,rows,ix]-logits[:,:,rows,1-ix]
    assert np.all((width*(rank[:,:,rows,1-ix]-rank_goal))>=0)
    correct=width>0
    mass=np.exp(-losses).sum(-1)
    assert mass.max()<1.00001
    flip=np.where(np.arange(n)%2==0,1,-1)
    # First/second query are reversed for alternating groups. Restore the original order for reporting.
    basic=[]
    pairs=hit.reshape(m,n,2,2).all(-1)
    for k,key in enumerate(keys):
        for frame in ['all',*sorted(set(d['frames']))]:
            idx=np.arange(n) if frame=='all' else np.flatnonzero(d['frames']==frame)
            z=width[k,idx]
            v=z.reshape(-1,2,2)
            cond=v.mean(-1)
            base=np.where(flip[idx]==1,0,1)
            basic.append(dict(source=tag,method=key,frame=frame,n=len(idx),correct=int(hit[k,idx].sum()),
                    accuracy=hit[k,idx].mean(),original=hit[k,idx,base].mean(),both=pairs[k,idx].mean(),
                    quartet=hit[k,idx].all(-1).mean(),pair_only=correct[k,idx].mean(),forced_pair=(v>0).all(-1).mean(),
                    forced_quartet=(v>0).all((1,2)).mean(),mass=mass[k,idx].mean(),nll=goal[k,idx].mean(),
                    C=cond.mean(),C_positive=(cond.mean(-1)>0).mean(),C_both=(cond>0).all(-1).mean()))
    decoded=[];rankdata=[];importance=[];bet={}
    for mode,codes,pred in [('full',labels,d['predictions']),('pool',restricted,d['restricted'])]:
        assert pred.shape==(m,n,len(codes),2)
        assert np.all((pred>=-1)&(pred<128256))
        assert np.isin(pred,np.r_[bank,-1]).all() if mode=='pool' else True
        if mode=='full':assert np.all((pred[:,:,codes.index('plain')]==top[:,:,:2])|(pred[:,:,codes.index('plain')]==-1))

        for k,key in enumerate(keys):
            for j,decoder in enumerate(codes):
                outcome=pred[k,:,j]
                perword=outcome==truth
                both=perword.all(-1)
                opposite=(outcome==truth[:,::-1]).all(-1)
                unord=(np.sort(outcome,axis=-1)==unique).all(-1)
                bet[mode,key,decoder]=both
                assert (both.astype(int)+opposite==unord).all()
                for frame in (['all',*sorted(set(d['frames']))] if decoder in ('raw','plain','prob') else ['all']):
                    ix=np.arange(n) if frame=='all' else np.flatnonzero(d['frames']==frame)
                    decoded.append(dict(source=tag,method=key,band=mode,size=128256 if mode=='full' else len(bank),
                              decoder=decoder,frame=frame,n=len(ix),hits=int(both[ix].sum()),paired=both[ix].mean(),
                              reversed=opposite[ix].mean(),pair_unordered=unord[ix].mean(),per_token=perword[ix].mean(),
                              missing=(outcome[ix]<0).any(1).mean()))
            if mode=='full':
                matches=bet[mode,key,'raw']
                for cut in (1,10,100,1000):
                    ever=(rank[k]<=cut).any(1)
                    allfour=(rank[k]<=cut).all(1)
                    rgoal=rank_goal[k]<=cut
                    for desc,mask in [('both-ever',ever.all(-1)),('neither-ever',~ever.any(-1)),('each-everywhere',allfour.all(-1)),('all-targets',rgoal.all(-1)),('at-least-one-never',~ever.all(-1))]:
                        rankdata.append(dict(source=tag,method=key,threshold=cut,event=desc,total=n,n=int(mask.sum()),
                                  success_and_event=int((matches&mask).sum()),raw_success=int(matches.sum()),
                                  rate=matches[mask].mean() if mask.any() else ''))
    for mode in ('full','pool'):
        for method in ('raw@6','raw@7','raw@8','raw@9','raw@10','az@8'):
            base=bet[mode,method,'raw']
            for name,decoder in [(method,'plain'),(method,'prob'),(method,'sd'),(method,'pair'),('raw@10','raw'),('az@8','raw')]:
                z=bet[mode,name,decoder]
                importance.append(dict(source=tag,mode=mode,method=method,ref_method=name,ref_decoder=decoder,
                    n=n,fix=int((base&~z).sum()),lost=int((~base&z).sum()),both=int((base&z).sum()),neither=int((~base&~z).sum()),
                    gain=base.mean()-z.mean()))
    print(tag,m,n,'full 6,8,10,AZ raw,prob,original pairs',[(method, *(bet['full',method,q].sum().item() for q in ('raw','prob','plain'))) for method in ['raw@6','raw@8','raw@10','az@8']],flush=True)
    if quick:return
    if tag=='be':
        check=bet['pool','raw@8','raw'].sum(),bet['pool','raw@10','raw'].sum(),bet['pool','az@8','raw'].sum()
        print('previous reports',check)
        assert np.allclose(check,[587,458,490],rtol=0.,atol=1.)
    else:
        verify_ioi(truth,top,width)
        intervals('bl-ioi-tests',n,keys,hit,pairs,mass,bet)
    for name,value in [('responses',basic),('factor',decoded),('ranks',rankdata),('paired',importance)]:save('bm-'+tag+'-'+name,value)

def verify_ioi(truth,top,width):
    from choicedata import ioi,Tokenizer,get
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    examples=ioi(tok)
    orient=[]
    for i in range(len(truth)):
        ix=[0,2,3,1] if i%2==0 else [2,0,1,3]
        group=[examples[i*4+j] for j in ix]
        expected=[r.targets[r.answer][0] for r in group]
        assert expected==truth[i,[0,1,1,0]].tolist() and all(r.freq[r.answer]==1 and r.freq[1-r.answer]==2 for r in group)
        orient.append([r.answer for r in group])
    index=np.asarray(orient)[None]
    swapped=np.random.default_rng(6254).integers(0,2,size=width.shape[1:])[None]
    gold=index^swapped
    diff=np.where(gold==0,width,-width)
    assert np.array_equal((diff>0)&(gold==0)|(diff<0)&(gold==1),width>0)
    print('IOI frequency baseline 4000/4000, randomized order verified',flush=True)
def intervals(stem,n,keys,hit,pairs,mass,bet):
    raw=keys.index('raw@8');edit=keys.index('az@8')
    data=[('free',hit[edit].mean(-1),hit[raw].mean(-1),.05),
          ('mass',mass[edit].mean(-1),mass[raw].mean(-1),2.),
          ('pair',pairs[edit].mean(-1),pairs[raw].mean(-1),.03),
          ('anonymous',bet['full','raw@8','raw'].astype(float),bet['full','raw@8','plain'].astype(float),.05)]
    out=[];rng=np.random.default_rng(25114)
    block=np.column_stack([a for _,a,b,c in data]+[b for _,a,b,c in data])
    v=np.concatenate([rng.multinomial(n,[1/n]*n,500).astype(float)@block/n for _ in range(50)])
    for i,(what,a,b,cut) in enumerate(data):
        j=i+len(data)
        y=v[:,i]/v[:,j] if what=='mass' else v[:,i]-v[:,j]
        delta=a.mean()/b.mean() if what=='mass' else a.mean()-b.mean()
        ntests=9 if what!='anonymous' else 1
        L,l,h,H=np.quantile(y,[.025/ntests,.025,.975,1-.025/ntests])
        out.append(dict(kind=what,count=n,A=a.mean(),B=b.mean(),estimate=delta,low=l,high=h,
                          threshold=cut,adjusted_lower=L,adjusted_upper=H,cleared=int(L>=cut)))
    save(stem,out)
if __name__=='__main__':
    if 'quick' in sys.argv:summary(Path('cache/bm-smoke/ioi.npz'),True)
    else:
        for name in ['be','ioi']:summary(Path('data/factorfull')/(name+'.npz'))
