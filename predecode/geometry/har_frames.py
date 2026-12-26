"""Frame recovery on HAR. Stronger intervention after J, no repeated train/test tuning."""
from audit import *
from readjust import *
def once(subjects,model,rbf,fold,seed,d=3):
    x,y,a=array('har','train');u,b,c=array('har','test')
    mask=np.isin(c,subjects);cal=u[~mask];xt=u[mask];y=b[mask]
    A,B,source,target,perm,q=make_pair(x,cal,d,seed)
    t0=time.monotonic();n=len(perm)
    pi0=np.argsort(perm)
    methods={name:(pi,U) for name,pi,U in hidden_frames(A,B,source,target)}
    methods['refine']=refine(A,B,source,target,*methods['polar'])
    for name,pi,U in hidden_frames(A,B,source,target,oracle=pi0):
        if name in ('pca_signs','polar'):methods['oracle_'+name]=(pi,U)
    methods['broken']=(np.arange(n),np.broadcast_to(np.eye(d,dtype='f'),q.shape))
    methods['native']=(pi0,q[pi0])
    pred=lambda z:np.stack([model(z),rbf.predict(z)]).astype('int8')
    base=pred(xt)
    save={'gold':y,'p':perm,'q':q,'cluster':np.unique(c[mask],return_inverse=True)[1]}
    observed=change_basis(xt,perm,q)
    done={}
    for name,(pi,U) in methods.items():
        key=pi.tobytes()+U.tobytes()
        if key not in done:
            v=change_basis(observed,pi,U.transpose(0,2,1))
            done[key]=pred(v)
            if name=='native':assert np.array_equal(done[key],base)
        ans=done[key]
        row=dict(fold=fold,seed=seed,dim=d,method=name,**metrics(pi,U,perm,q),windows=len(y),
            nn=int((ans[0]==y).sum()),rbf=int((ans[1]==y).sum()),nn_agree=int((ans[0]==base[0]).sum()),rbf_agree=int((ans[1]==base[1]).sum()))
        save[name]=ans;save[name+'_pi']=pi;save[name+'_u']=U
        print(row,'seconds',round(time.monotonic()-t0,1),flush=True)
        yield row
    np.savez_compressed(f'reports/har/frame-{fold}-{d}-{seed}.npz',**save)
def main(d=3):
    x,y,a=array('har','train');u,b,c=array('har','test')
    pred=netfn(x,y);rbf=SVC(C=10).fit(x,y)
    records=[]
    for seed in (91032,78360,329724):
        for i,held in enumerate(folds(c)):
            records.extend(once(held,pred,rbf,i,seed+i,d))
            table('har_frames'+str(d),records)
if __name__=='__main__':main(*map(int,sys.argv[1:]))
