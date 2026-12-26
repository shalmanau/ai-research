"""Develop the pose solver on the five declared participants; test elsewhere after freezing."""
from attitude import *
from classifier import predictor,ckpt,out as out_dir
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
def build_channels(v):
    z,s=submatrix(v)
    u=vector(v.grav)
    local=[]
    for a in range(2):
        m=z[a,a,IDS,IDS]
        e=np.linalg.eigvalsh(m)
        spectral=np.stack([((m@u[...,None])[:,:,0]*u).sum(1),np.linalg.norm((m@u[...,None])[:,:,0],axis=1)],1)
        local.extend([np.log(s[a])[:,None],e,spectral])
    w=z[0,1,IDS,IDS]
    local.extend([np.linalg.svd(w,compute_uv=False),np.trace(w,axis1=-2,axis2=-1)[:,None],
                  np.einsum('ia,iab,ib->i',u,w,u)[:,None]])
    return np.concatenate(local,axis=1)
def train_roles(fold):
    # Stronger baseline with individual blocks and role labels at source.
    X=[];Y=[]
    for i in source_ids(fold):
        for key in ('level','diff'):
            s=single(i,'ideal',key=key)
            if key=='level':r=build_channels(s)
            else:r=np.c_[r,build_channels(s)]
        X.append(r);Y.append(IDS)
    X,Y=np.concatenate(X),np.concatenate(Y)
    model=ExtraTreesClassifier(n_estimators=256,random_state=9081,max_features=.6,n_jobs=1).fit(X,Y)
    svm=make_pipeline(StandardScaler(),SVC(C=10,decision_function_shape='ovr')).fit(X,Y)
    def predict(bs):
        r=np.concatenate([build_channels(b) for b in bs],1)
        return linear_sum_assignment(-model.predict_proba(r).T)[1],linear_sum_assignment(-svm.decision_function(r).T)[1]
    return predict
def allmethods(As,Bs,known,rolepred=None,dev=False):
    a=As[0];b=Bs[0];eye=np.tile(np.eye(3),(9,1,1))
    yield 'raw',IDS,eye
    pi,U=refit(a,b,known=known)
    yield 'q24',pi,U
    pcont,ucont=continuous_refit(a,b,known)
    yield 'qcont',pcont,ucont
    F0,V=frame_cost(a,b);C=scalar_cost(a,b)
    p0=IDS if known else linear_sum_assignment(C+F0)[1]
    yield 'local',p0,V[IDS,p0]
    if not known:
        ps=linear_sum_assignment(C)[1]
        yield 'scalar',ps,V[IDS,ps]
    if rolepred is not None and not known:
        for name,pi in zip(('trees','svc'),rolepred(Bs)):
            yield name,pi,V[IDS,pi]
        yield 'trees-q24',rolepred(Bs)[0],Q[cost24(a,b)[IDS,rolepred(Bs)[0]].argmin(1)]
    for n in (1,2):
        P,V,C=orders(As[:n],Bs[:n],24,known)
        z=V[IDS[None],P]
        if not known:
            pg=make_candidates(As[:n],Bs[:n],1)[0]
            yield 'graph'+str(n),pg,V[IDS,pg]
        for k,kw in [('joint',{}),('only-local',dict(off=0.)),('no-ag',dict(cross=0.)),('gravity',dict(mu=5.))]:
            if k!='joint' and n==2:continue
            u,score=local_solve(As[:n],Bs[:n],P,z,**kw)
            j=score.argmax()
            yield k+str(n),P[j],u[j]
            if k=='joint':
                jp=int(np.where((P==p0).all(1))[0][0])
                yield 'initfix'+str(n),P[jp],u[jp]
            if dev and k=='joint':
                s=(score-C[IDS[None],P].sum(1)).argmax()
                yield 'penalty'+str(n),P[s],u[s]
    if not known:yield 'identify-only',p0,eye
def row_metrics(y,pred):
    return dict(correct=int((y==pred).sum()),accuracy=round(100*np.mean(pred==y),6),
           macrof1=round(100*f1_score(y,pred,average='macro',labels=np.unique(y),zero_division=0),6))
def cal_windows(i):
    data=open_rows(i,'self')
    l=np.arange(0,len(data)-99,100)
    idx=l[l%1000<=300,None]+np.arange(100)
    idx=idx[(np.abs(np.diff(data[idx,0],axis=1)-.02)<.005).all(1)]
    assert np.all(idx%1000<400)
    return data[idx,1:-1].reshape(-1,100,9,2,3).copy()
def trial(fold,pred,*args,seed=3107,dev=False,adabn=False,tag='base',**kw):
    As=[references(fold,key=k) for k in ('level','diff')]
    rpred=train_roles(fold)
    t0=time.monotonic()
    for person in GROUPS[fold]:
        Bs=[single(person,'self',key=k) for k in ('level','diff')]
        raw,y,dates=windows(person,'self')
        if adabn:cal=cal_windows(person)
        for scenario in ('open','hidden','random'):
            p,R=rig(person,scenario)
            target=[b.move(p,R) for b in Bs]
            x=wire(raw,p,R)
            z={'truth':y.astype('int8'),'changed_p':p,'changed_R':R}
            if adabn:calx=wire(cal,p,R)
            cached={}
            for method,pi,U in allmethods(As,target,scenario=='open',rpred,dev):
                assert np.array_equal(np.sort(pi),IDS)
                assert np.max(abs(U@U.swapaxes(1,2)-np.eye(3)))<1e-5 and (np.linalg.det(U)>.999).all()
                val=applymap(x,pi,U)
                key=hashlib.sha256(val.tobytes()).hexdigest()
                z[method+'_pi']=pi.astype('int8');z[method+'_U']=U
                if key not in cached:cached[key]=pred(val).argmax(1)
                v=cached[key]
                z[method+'_y']=v.astype('int8')
                q=dict(fold=fold,person=person,seed=seed,network=tag,scenario=scenario,method=method,
                    windows=len(y),sensors=int((p[pi]==IDS).sum()),bn=0,**row_metrics(y,v))
                yield q
                if adabn and method in ('raw','q24','joint1','joint2','local','initfix1'):
                    v=pred(val,adapt=applymap(calx,pi,U)).argmax(1)
                    z[method+'_bn_y']=v.astype('int8')
                    yield dict(q,bn=1,**row_metrics(y,v))
            np.savez_compressed(out_dir/f'field-{tag}-{fold}-{seed}-{person}-{scenario}.npz',**z)
            print(person,scenario,'time',round(time.monotonic()-t0,1),flush=True)
def main(fold,seed=3107,tag='base',adabn=True,extension=''):
    p=predictor(fold,seed,tag)
    rows=[]
    for r in trial(fold,p,seed=seed,dev=fold==0,tag=tag,adabn=adabn):
        rows.append(r)
        if not r['bn'] and r['method'] in ['raw','q24','local','joint1','joint2']:
            print(r['person'],r['scenario'],r['method'],r['sensors'],r['accuracy'],flush=True)
    table(f'field_eval_{tag}_{fold}_{seed}'+extension,rows)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3107,sys.argv[3] if len(sys.argv)>3 else 'base')
