"""Recompute native and reconnected model decisions and evaluate wiring equivalence."""
from har import *
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
def netfn(x,y):
    # Independent NumPy replay of the saved network in evaluation mode.
    import torch
    state={n:v.numpy() for n,v in torch.load('results/harmlp.pt',weights_only=True,map_location='cpu').items()}
    m=x.mean(0);d=x.std(0).clip(min=.01)
    def f(u):
        z=(u-m)/d
        from scipy.special import ndtr
        for k,r in (('0','1'),('4','5'),('8',None)):
            z=z@state[k+'.weight'].T+state[k+'.bias']
            if r:
                z=(z-state[r+'.running_mean'])/np.sqrt(state[r+'.running_var']+1e-5)
                z=z*state[r+'.weight']+state[r+'.bias']
                z=z*ndtr(z)
        return z.argmax(1)
    return f
def table(tag,rows):
    with open('results/'+tag+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def audit():
    x,y,a=array('har','train');u,b,c=array('har','test')
    pred=netfn(x,y)
    zz=Path('reports/har')
    M=np.load(zz/'mappings.npz')
    out=[];errors=[];clusters=[];gold=[]
    for i,holdout in enumerate(folds(c)):
        query=np.isin(c,holdout)
        z=np.load(zz/f'{i}.npz')
        assert np.array_equal(b[query],z['gold'])
        clusters.extend((z['cluster']+3*i).tolist());gold.extend(z['gold'].tolist())
        for mk in M:
            if not mk.endswith('_'+str(i)):continue
            method=mk[:-2]
            pi,p=M[mk].astype('i')
            assert np.array_equal(p,np.random.default_rng(10153+i).permutation(x.shape[1]))
            assert np.array_equal(np.sort(pi),np.arange(len(pi)))
            r=p[pi]
            v=u[query][:,r];primary=z[method]
            assert np.array_equal(pred(v),primary[0]),(i,method)
            same_train=(x==x[:,r]).all(0)
            same_test=(u==u[:,r]).all(0)
            diff=abs(v-u[query])
            out.append(dict(fold=i,method=method,raw=int((r==np.arange(len(r))).sum()),equiv=int(same_train.sum()),
              same_test=int(same_test.sum()),disagree_nn=int((primary[0]!=z['connected'][0]).sum()),
              disagree_svm=int((primary[1]!=z['connected'][1]).sum()),nonzero_values=int((diff>0).sum()),
              max_deviation=float(diff.max()),RMS=float(np.sqrt((diff**2).mean()))))
            if method=='coarse':
                for w in np.where(~same_train)[0]:
                    errors.append(dict(fold=i,feature=int(w),predicted=int(r[w]),corr=float(np.corrcoef(x[:,w],x[:,r[w]])[0,1]),
                                      max_abs=float(diff[:,w].max())))
    table('har_audit',out);table('har_errors',errors)
    print('independent_numpy_network',len(M),'maps verified')
    print('distinct input columns',len(np.unique(x.T,axis=0)))
    print('errors',errors,flush=True)
    stats=[]
    predictions=[]
    for i in range(3):predictions.append(dict(np.load(zz/f'{i}.npz')))
    G=np.array(gold);groups=np.array(clusters)
    rng=np.random.default_rng(8293)
    ix=rng.integers(0,9,(10000,9))
    sizes=np.bincount(groups)
    def ci(a):
        s=np.bincount(groups,weights=a)
        return np.quantile(s[ix].sum(1)/sizes[ix].sum(1),[.025,.975])
    def correct(m,j):
        return np.concatenate([p[m][j] for p in predictions])==G
    for method in sorted({r['method'] for r in out}):
        rows=[r for r in out if r['method']==method]
        for j in [0,1]:
            v=correct(method,j);ref=correct('coarse',j)
            diff=ref.astype('f')-v
            low,high=ci(diff)
            stats.append(dict(method=method,model=['MLP','SVC'][j],n=len(G),correct=int(v.sum()),accuracy=round(100*v.mean(),4),
                  raw_channels=sum(r['raw'] for r in rows),equiv_channels=sum(r['equiv'] for r in rows),total_channels=3*x.shape[1],
                  disagree=sum(r['disagree_nn' if not j else 'disagree_svm'] for r in rows),coarse_gain=round(100*diff.mean().item(),4),
                  low_pp=round(100*low,4),high_pp=round(100*high,4),fix=int((ref&~v).sum()),breaks=int((~ref&v).sum())))
    table('har_combined',stats)
    for r in stats:
        if r['method'] in ('coarse','raw','disconnected','mid'):print(r,flush=True)
def reduce():
    x,y,a=array('har','train');u,b,c=array('har','test')
    _,keep=np.unique(x.T,axis=0,return_index=True)
    keep=np.sort(keep);x=x[:,keep];u=u[:,keep]
    model=SVC(C=10).fit(x,y)
    K=corr(x);n=len(K);out=[];t0=time.monotonic()
    for i,holdout in enumerate(folds(c)):
        query=np.isin(c,holdout);seed=41153+i
        perm=np.random.default_rng(seed).permutation(n)
        cal=u[~query][:,perm];q=u[query][:,perm]
        gold=b[query]
        plain=model.predict(u[query])
        select=np.random.default_rng(5136+i).permutation(len(cal))
        for size in (len(cal),1024,512,256,128,64):
            sample=cal[select[:size]]
            H=corr(sample)
            for mode in ('coarse','raw','mid'):
                P=next(algo(K,H,mode,20))[1]
                ind=mapping(P);r=perm[ind]
                acc=int((r==np.arange(n)).sum())
                guess=model.predict(q[:,ind])
                row=dict(fold=i,method=mode,cal=len(sample),conditions='all' if size==len(cal) else str(size),
                    correct=acc,channels=n,n=len(guess),preserved=int((guess==plain).sum()),SVC=int((guess==gold).sum()),native=int((plain==gold).sum()))
                out.append(row)
                print(i,mode,len(sample),acc,row['SVC'],row['native'],round(time.monotonic()-t0,1),flush=True)
            table('har_reduced',out)
if __name__=='__main__':audit();reduce()
