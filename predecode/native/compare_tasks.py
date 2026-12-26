"""Item-paired analysis on external tasks. Does not fit a policy, threshold, or decoder."""
from pathlib import Path
import math,csv,sys
import numpy as np
from scipy.stats import binomtest
MCP=('hella','easy','arc')
def truth_data(a):
    rows=a['metrics']
    tok=a['token'];index=a['index'];choice=a['choice']
    n,m,k=rows.shape
    methods=list(map(str,a['methods']))
    assert methods[0]=='full' and len(set(methods))==len(methods)==m
    assert k==5 and np.isfinite(rows).all() and np.isfinite(tok).all()
    assert tok.shape==(m,int(a['length'].sum()),4)
    assert np.all(a['length']>0) and np.all(a['prefix']>0)
    # Reconstruct each alternative from its individual predicted tokens.
    st=np.cumsum(np.r_[0,a['length'][:-1]])
    assert np.allclose(np.add.reduceat(tok.astype('d'),st,axis=1).transpose(1,0,2),rows[:,:,:4],rtol=1.e-6,atol=1.e-6)
    assert np.all(np.minimum.reduceat(tok[:,:,1],st,axis=1).T==rows[:,:,4])
    assert np.array_equal(rows[:,0,2],a['length'])
    assert abs(rows[:,0,3]).max()<1.e-5
    order=np.lexsort((choice,index));ix=index[order]
    first=np.flatnonzero(np.r_[True,ix[1:]!=ix[:-1]])
    length=np.diff(np.r_[first,n])
    starts=order[first];target=a['target'][starts];group=a['group'][starts]
    assert (target>=0).all() and (target<length).all()
    assert np.array_equal(a['target'][order],np.repeat(target,length))
    assert np.array_equal(a['group'][order],np.repeat(group,length))
    assert np.array_equal(choice[order],np.arange(n)-np.repeat(first,length))
    assert np.array_equal(a['prefix'][order],np.repeat(a['prefix'][starts],length)) or a['cut'].max()
    goal=order[first+target];assert np.array_equal(choice[goal],target)
    return methods,(group,goal,order,length,first,target)
def itemize(a,key):
    methods,(group,goal,order,length,start,target)=truth_data(a)
    totals=a['metrics'].astype('d')
    score=totals[goal]
    unit=a['length'][goal].astype('d')
    n=len(unit);items=np.ones(n)
    out={}
    if key in MCP:
        assert (length>=2).all()
        def decide(norm):
            # np.argmin breaks ties in original choice order.
            cost=totals[order,:,0]/norm[order,None]
            padded=np.full((n,length.max(),len(methods)),np.inf)
            rows=np.repeat(np.arange(n),length)
            col=np.arange(len(cost))-np.repeat(start,length)
            padded[rows,col]=cost
            return padded.argmin(1)
        for tag,norm in [('sum',np.ones(len(totals))),('char',a['chars']),('tok',a['length'])]:
            p=decide(norm)
            out['acc_'+tag]=(100.*(p==target[:,None]),items)
            out['decision_'+tag]=(100.*(p==p[:,:1]),items)
    else:
        assert np.all(length==1)
        if key=='lambada':out['exact_word']=(100.*score[:,:,4],items)
    out.update(dict(nll_item=(score[:,:,0],items),nll_tok=(score[:,:,0],unit),top1_tok=(100.*score[:,:,1],unit),
        agree_tok=(100.*score[:,:,2],unit),kl_tok=(score[:,:,3],unit)))
    assert all(x.shape==(n,len(methods)) for x,_ in out.values())
    return methods,group,out
def draws(out,group,B,seed):
    """The bootstrap samples clusters uniformly, retaining every item in each cluster."""
    codes,g=np.unique(group,return_inverse=True)
    count=len(codes);m=next(iter(out.values()))[0].shape[1]
    cols=np.hstack([np.c_[v,w] for v,w in out.values()])
    sums=np.zeros((count,cols.shape[1]),'d')
    np.add.at(sums,g,cols)
    rng=np.random.default_rng(seed)
    res=np.empty((B+1,len(out),m+1),'d')
    res[0]=sums.sum(0).reshape(len(out),m+1)
    for i in range(1,B+1,96):
        b=min(96,B+1-i);r=rng.integers(count,size=(b,count))+np.arange(b)[:,None]*count
        w=np.bincount(r.ravel(),minlength=count*b).reshape(b,count)
        res[i:i+b]=(w@sums).reshape(b,len(out),m+1)
    stats=res[:,:,:-1]/res[:,:,-1:]
    return stats[0],stats[1:]
def contrasts(names):
    for i,h in enumerate(names):
        if i==0:continue
        yield i,0
        if '-' not in h:continue
        kind,r=h.rsplit('-',1)
        if 'raw-'+r in names and kind!='raw':yield i,names.index('raw-'+r)
        if kind!='raw':
            for key in ['pre','hcd','zcd','repeat','analytical','shared','separate','train','noise','tempraw','tempradius','taps','noise24','train24','shared24','repeated24','same24']:
                q=key+'-'+r
                if q in names and i>names.index(q):yield i,names.index(q)
def measure(key,a,B=10000,seed=81773):
    modes,group,out=itemize(a,key)
    estimate,boot=draws(out,group,B,seed)
    n=len(group);n2=len(set(group));tokens=int(out['nll_tok'][1].sum())
    common=dict(task=key,n=n,clusters=n2,tokens=tokens,reps=B,seed=seed)
    raw=[];comp=[]
    for j,(metric,(v,w)) in enumerate(out.items()):
        lo,hi=np.quantile(boot[:,j],[.025,.975],axis=0)
        for i,k in enumerate(modes):
            raw.append(dict(**common,metric=metric,method=k,estimate=estimate[j,i],lower=lo[i],upper=hi[i]))
        cc=list(dict.fromkeys(contrasts(modes)))
        if not cc:continue
        ia,ib=np.array(cc).T
        lows,highs=np.quantile(boot[:,j,ia]-boot[:,j,ib],[.025,.975],axis=0)
        for z,(i,h) in enumerate(cc):
            gain=loss=p=''
            if metric.startswith('acc_') or metric=='exact_word':
                gain=int((v[:,i]>v[:,h]).sum());loss=int((v[:,i]<v[:,h]).sum())
                if n2==n:p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.
            comp.append(dict(**common,metric=metric,method=modes[i],reference=modes[h],
                   delta=estimate[j,i]-estimate[j,h],lower=lows[z],upper=highs[z],
                   gains=gain,losses=loss,mcnemar_exact_two_sided_unadjusted=p))
    return raw,comp
def table(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def analyze(base,prefix,B=10000):
    raw=[];comp=[]
    for key in ['lambada','easy','arc','hella','human','mbpp']:
        fs=list(Path(base).rglob(key+'-0.npz'))
        if not fs:continue
        assert len(fs)==1,fs
        with np.load(fs[0]) as a:r,c=measure(key,a,B=B)
        raw+=r;comp+=c
        view={'lambada':'exact_word','human':'nll_tok','mbpp':'nll_tok'}.get(key,'acc_char')
        print(key,view,r[0]['n'],r[0]['clusters'],{p['method']:round(p['estimate'],4) for p in r if p['metric']==view},flush=True)
        for p in c:
            if p['metric']==view and p['reference']=='raw-2' and p['method']=='pre-2':
                print(key,'pre − raw',np.round([p['delta'],p['lower'],p['upper']],4),p['gains'],p['losses'],flush=True)
        table(prefix+'-task.csv',raw);table(prefix+'-paired.csv',comp)
    assert raw
def test():
    # 3 questions, shuffled choices, two shared source IDs and variable lengths.
    r=np.random.default_rng(128)
    lengths=np.array([1,1,1,2,2,3,1])
    indices=np.array([19,41,19,27,41,41,27])
    choice=np.array([1,2,0,1,1,0,0]);target=np.where(indices==27,1,0)
    cost=np.array([1,3,2,4,4,5,3])
    correct0=np.array([1,1,0,0,1,1,1])
    alt=np.zeros((2,lengths.sum(),4),'f')
    alt[0,:,0]=np.repeat(cost/lengths,lengths);alt[0,:,2]=1.
    alt[0,:,1]=np.repeat(correct0,lengths)
    alt[1,:,0]=np.repeat(((choice!=target)+1)/lengths,lengths)
    starts=np.cumsum(np.r_[0,lengths[:-1]])
    stats=np.add.reduceat(alt.astype('d'),starts,axis=1).transpose(1,0,2)
    a=dict(token=alt,metrics=np.concatenate([stats,np.minimum.reduceat(alt[:,:,1],starts,axis=1).T[:,:,None]],-1),
          index=indices,choice=choice,target=target,group=np.where(indices==19,'A','B'),prefix=indices,length=lengths,chars=lengths,methods=['full','raw-2'])
    raw,comp=measure('hella',a,B=201)
    q={(z['metric'],z['method']):z['estimate'] for z in raw}
    assert q['acc_sum','full']==0 and q['acc_sum','raw-2']==100
    assert abs(q['acc_char','full']-200/3)<1.e-7
    assert abs(q['nll_tok','full']-11/6)<1.e-7
    assert comp[0]['gains']==3 and comp[0]['losses']==0 and comp[0]['mcnemar_exact_two_sided_unadjusted']==''
    assert set((row['clusters'],row['n']) for row in raw)=={(2,3)}
    print('item order, source clustering, scores and exact paired comparison passed')
if __name__=='__main__':
    if len(sys.argv)==1:test()
    else:analyze(*sys.argv[1:3])
