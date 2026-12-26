"""Frozen BC comparisons of static two-byte edits on six continuation tasks."""
from compare_tasks import itemize,table,np,Path,binomtest,sys,draws
TASKS={'lambada':5153,'easy':2376,'arc':1172,'hella':1024,'human':164,'mbpp':500}
ACCURACY={'lambada':'exact_word','hella':'acc_char','easy':'acc_sum','arc':'acc_sum'}
PRIMARY=['full','raw-1','raw-2','az-2','feedback-2','radial-2','pre-2','pulse-2','fixed-2']
FIELDS=['index','target','choice','group','prefix','cut','chars','length']
def open_npz(home,k):
    files=list(Path(home).rglob(k+'-0.npz'));assert len(files)==1,files
    with np.load(files[0],allow_pickle=False) as g:return dict(g)
def joint(k,a,b=None):
    methods,blocks,v=itemize(a,k)
    assert set(methods)==set(PRIMARY)
    checks=[]
    if b is None:return methods,blocks,v,checks
    ref,ident,u=itemize(b,k)
    assert all(np.array_equal(a[field],b[field]) for field in FIELDS)
    assert np.array_equal(ident,blocks) and set(u)==set(v)
    overlap=[h for h in methods if h in ref]
    assert set(overlap)=={'full','raw-1','raw-2','pre-2'}
    for h in overlap:
        diag=np.abs(a['token'][methods.index(h)]-b['token'][ref.index(h)])
        assert np.isfinite(diag).all()
        checks.append(dict(task=k,method=h,tokens=len(diag),max_nll=diag[:,0].max(),avg_nll=diag[:,0].mean(),
                 max_kl=diag[:,3].max(),avg_kl=diag[:,3].mean(),diff_top1=int(diag[:,1].sum()),diff_agree=int(diag[:,2].sum())))
        assert diag.mean(0).max()<.003,checks[-1]
    add=[h for h in ref if h not in overlap]
    for met,(val,w) in v.items():
        assert np.array_equal(u[met][1],w)
        v[met]=np.column_stack([val,u[met][0][:,[ref.index(h) for h in add]]]),w
    return methods+add,blocks,v,checks
def score(task,methods,blocks,values,B=20000,seed=510773):
    q=[];pairs=[];primary=[];recovered=[]
    f=methods.index('full');r=methods.index('raw-2')
    levels=[.025/10,.025,.975,1-.025/10]
    est,res=draws(values,blocks,B,seed)
    assert np.isfinite(res).all() and np.isfinite(est).all()
    for j,(met,source) in enumerate(values.items()):
        ismain=met=='nll_tok' or met==ACCURACY.get(task)
        higher=not met.startswith(('nll','kl'))
        v,w=source
        data=np.vstack([est[j],res[:,j]])
        mult=1. if higher else -1.
        denom=mult*(data[:,f]-data[:,r])
        base=dict(task=task,n=len(blocks),n_groups=len(set(blocks)),metric=met,length=int(w.sum()),bootstrap=B,seed=seed)
        ci=np.quantile(data[1:],[.025,.975],axis=0)
        for i,k in enumerate(methods):q.append(dict(**base,method=k,value=data[0,i],low=ci[0,i],high=ci[1,i]))
        for name in ('az-2','feedback-2','radial-2','pre-2','pulse-2','fixed-2'):
            idx=methods.index(name)
            if ismain:
                gain=mult*(data[:,idx]-data[:,r])
                frac=gain[0]/denom[0] if denom[0]>0 else ''
                rec=mult*(data[:,idx]-data[:,r])-(2./3.)*denom
                lo,hi=np.quantile(rec[1:],[.025,.975])
                recovered.append(dict(**base,method=name,observed_gap=denom[0],gain=gain[0],fraction=frac,
                    excess_two_thirds=rec[0],low_excess=lo,high_excess=hi))

            for ix,ctrl in enumerate(methods):
                if idx==ix:continue
                if name!='az-2' and ctrl not in ['full','raw-2','raw-1','pre-2']:continue
                diff=mult*(data[:,idx]-data[:,ix])
                l0,l1,h1,h0=np.quantile(diff[1:],levels)
                d=(v[:,idx]-v[:,ix])*mult
                pos=int((d>0).sum());neg=int((d<0).sum())
                p=''
                if met.startswith('acc_') or met=='exact_word':
                    if len(set(blocks))==len(blocks) and pos+neg>0:p=binomtest(pos,pos+neg).pvalue
                row=dict(**base,method=name,ref=ctrl,gain=diff[0],lo=l1,hi=h1,simlo=l0,simhi=h0,
                    wins=pos,losses=neg,mcnemar_unadj=p)
                pairs.append(row)
                if ismain and name=='az-2' and ctrl=='raw-2':
                    primary.append(row)
                    print(task,met,'BC',np.round([data[0,r],data[0,idx],data[0,f],diff[0],l0,h0],5),flush=True)
    return q,pairs,primary,recovered
def compare(base='data/fired',controls='data/nforge',B=20000):
    Q,P,G,R,C=[],[],[],[],[]
    for k,n in TASKS.items():
        a=open_npz(base,k)
        b=open_npz(controls,k) if controls else None
        methods,blocks,v,checks=joint(k,a,b)
        assert len(blocks)==n
        q,p,g,r=score(k,methods,blocks,v,B=B)
        Q+=q;P+=p;G+=g;R+=r;C+=checks
        for label,rows in [('models',Q),('pairs',P),('primary',G),('recovered',R),('repeat',C)]:
            if rows:table('results/bc-'+label+'.csv',rows)
        del a,b
    assert len(G)==10
    print('number of primary improvements',sum(x['simlo']>0 for x in G))
def test():
    # A two-token item, a one-token item, a three-token item, tested in a different order.
    size=np.array([2,1,3]);n=len(PRIMARY)
    token=np.zeros((n,6,4),'d')
    for j in range(n):
        token[j,:,0]=1+j*.1
        token[j,:,1]=(np.arange(6)<j+1)
        token[j,:,2]=1.
        token[j,:,3]=.1*j
    zid=PRIMARY.index('az-2')
    raw=PRIMARY.index('raw-2')
    token[zid,:,1]=1;token[zid,:,0]=.5
    a=np.add.reduceat(token,[0,2,3],axis=1)
    num=np.minimum.reduceat(token[:,:,1],[0,2,3],axis=1)
    example=dict(metrics=np.concatenate([a,num[...,None]],-1).transpose(1,0,2),token=token,
       length=size,group=np.array(['a','b','c']),prefix=size+2,index=np.array([25,5,9]),choice=np.zeros(3,'i'),
       target=np.zeros(3,'i'),chars=size*2,cut=np.zeros(3,'i'))
    alt={**example,'methods':np.array(PRIMARY)}
    cols=[0,raw,1,PRIMARY.index('pre-2'),4]
    b={**example,'methods':np.array(['full','raw-2','raw-1','pre-2','taps-2']),'token':token[cols],'metrics':example['metrics'][:,cols]}
    modes,blocks,values,ident=joint('lambada',alt,b)
    Q,P,G,R=score('lambada',modes,blocks,values,B=500)
    assert len(G)==2 and len(ident)==4 and modes[-1]=='taps-2'
    a,b=G
    assert a['metric']=='exact_word' and a['wins']==1 and abs(a['gain']-100/3)<1e-10
    assert b['metric']=='nll_tok' and b['wins']==3 and abs(b['gain']-.7)<1e-10
    print('KL, NLL, exact word, joint reconstruction and signed paired scores OK')
if __name__=='__main__':
    if 'test' in sys.argv:test()
    else:compare()
