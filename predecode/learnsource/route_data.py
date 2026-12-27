"""Cross-fitted source probabilities for temporal reliability learning on book-disjoint folds."""
from route_collect import *
from ngram import grams,Table,CountSource
from functools import lru_cache

INPUTS=('base','temperature','cos','suffix','ngram')
SPLITS=('book','random','window')
SIZES={'tiny':128,'full':1280}
FLAGS=('letter','part','capital')
FREQ=tuple(item+str(length) for length in (1,2,3) for item in ('count','ratio','known'))
FIELDS=('bias',*CTX,'age',*FLAGS,*FREQ)
HISTORY=tuple(lag+k for lag in ('past_','mean_') for k in INPUTS)

def read_trace(seed,part):
    path=CACHE/f'route-{part}-{seed}.npz'
    rec=json.loads((ROUTE/f'input-{part}-{seed}.json').read_text())
    assert rec['sha']==sha(path) and rec['source']==sha(CACHE/f'segment-{part}.npz')
    assert rec['seed']==seed and rec['part']==part and tuple(rec['keys'])==CTX
    with np.load(path) as a:
        out={k:a[k] for k in a}
    return out

def apply_table(table,tokens,omit=False):
    """The count of all completions and the number of types are defined before the label."""
    pred=table.scores(tokens,omit)[4,.75]
    size=len(tokens)
    context=np.zeros((size,T,len(FREQ)))
    for i,k in enumerate((2,3,4)):
        index=grams(tokens[:,:-1],k-1)*V
        bank=table.tables[k]
        _,counts,types=bank.query(index)
        if omit:
            assert table.n==size
            offsets=V**k*np.arange(size,dtype='int64')[:,None]
            within=Table(grams(tokens,k)+offsets,bank,V**k)
            _,remove,drop=within.query(index+offsets)
            counts-=remove;types-=drop
        assert np.all((counts>=types)&(types>=0))
        slot=context[:,k-2:,3*i:3*i+3]
        slot[:,:,0]=np.log1p(counts)/8.
        slot[:,:,1]=types/np.maximum(counts,1)
        slot[:,:,2]=counts>0
    return pred,context

def folds(topics,split):
    if split=='book':return topics
    if split=='random':return np.random.default_rng(10253+len(topics)).permutation(topics)
    if split=='window':return np.arange(len(topics))
    raise ValueError(split)

def training_data(tokens,topics,split):
    n=len(tokens)
    labels=folds(topics,split)
    if split=='window':return apply_table(CountSource(tokens),tokens,True)
    p=np.zeros((n,T));x=np.zeros((n,T,len(FREQ)))
    for group in np.unique(labels):
        selection=labels==group
        assert selection.any() and (~selection).any()
        p[selection],x[selection]=apply_table(CountSource(tokens[~selection]),tokens[selection])
    assert np.all((p>0)&(p<=1))
    return p,x

def design(tokens,trace,ngram):
    """Conditioning fields are left-aligned. Each past loss first appears on the next step."""
    prior,support=ngram
    n=len(tokens)
    obs=trace['obs'][:n].astype(float)
    likelihood=trace['details'][:n]
    values=np.concatenate((likelihood,prior[:,:,None]),2)
    assert np.all(values>=0.) and np.all(values<=1.+1.e-10) and np.all(values[:,:,0]>0)
    flags=np.stack([f.numpy()[tokens[:,:-1]] for f in (LEX,PART,CAP)],2)
    step=np.tile(np.arange(T)[None,:,None]/T,(n,1,1))
    core=np.concatenate((np.ones_like(step),obs,step,flags,support),2)
    assert core.shape[2]==len(FIELDS)
    realised=np.log(np.clip(values/values.mean(2,keepdims=True),np.exp(-4.),np.exp(2.)))
    recent=np.zeros_like(realised)
    recent[:,1:]=realised[:,:-1]/2.
    running=np.zeros_like(realised)
    for i in range(1,T):running[:,i]=.875*running[:,i-1]+.125*recent[:,i]
    features=np.concatenate((core,recent,running),2)
    assert features.shape[2]==len(FIELDS)+len(HISTORY)
    return dict(x=t.from_numpy(features),v=t.from_numpy(values))

def verify_data(seed=21713):
    data=load('segment-train',128)
    tokens,topics=data['tokens'],data['topic']
    trace=read_trace(seed,'train')
    summary={};worst=0.
    for split in SPLITS:
        pred,inputs=training_data(tokens,topics,split)
        labels=folds(topics,split)
        for i in (0,15,51,127):
            fresh=CountSource(tokens[labels!=labels[i]])
            prob,ctx=apply_table(fresh,tokens[i:i+1])
            err=float(np.abs(prob[0]-pred[i]).max())
            worst=max(worst,err)
            assert err<1.e-12 and np.array_equal(ctx[0],inputs[i])
        ids=np.unique(labels,return_counts=True)[1]
        summary[split]=dict(n=len(labels),groups=len(ids),sizes=ids.tolist(),
                table_entries=int(len(labels)**2-ids@ids))
    assert summary['book']['sizes']==summary['random']['sizes']
    # The source for each test is held fixed here, even as the held-out sequence changes.
    demo=tokens[:6].copy()
    table=CountSource(tokens[6:])
    batch=design(demo,trace,apply_table(table,demo))
    tests=0
    for tick in (0,1,2,9,24,51,86,95):
        altered=demo.copy()
        altered[:,tick+1:]=(altered[:,tick+1:]+83)%V
        fake={k:v[:6].copy() for k,v in trace.items()}
        fake['details'][:,tick:]=.25
        fake['obs'][:,tick+1:]=4.
        new=design(altered,fake,apply_table(table,altered))
        assert t.equal(batch['x'][:,:tick+1],new['x'][:,:tick+1])
        tests+=6*(tick+1)
    return dict(folds=summary,causal=tests,max_recount_error=worst)
