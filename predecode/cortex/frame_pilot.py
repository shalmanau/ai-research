from match import *
from frames import *
def pilot(lang,dims,model='q05',k=12,seed=1160):
    X=get(model,'wiki',k)
    if lang=='split':
        Y=X[24:];X=X[:24]
    else:Y=get(model,lang,k)
    A=preproc(X);B=preproc(Y)
    out=[];t0=time.monotonic()
    for d in dims:
        pair=make_pair(A,B,d,seed+d)
        x,y,a,b,p,q=pair
        for method in ('coarse','oracle'):
            est=np.argsort(p) if method=='oracle' else None
            for name,pi,U in hidden_frames(x,y,a,b,oracle=est):
                rec=metrics(pi,U,p,q)
                pred=reconstruct(A[:100],p,q,pi,U)
                recon=np.linalg.norm(pred-A[:100])/np.linalg.norm(A[:100])
                row=dict(model=model,lang=lang,layer=k,seed=seed+d,d=d,mode=method,method=name,**rec,activation_diagnostic=float(recon))
                out.append(row)
                print(d,method,name,rec['correct'],rec['n'],rec['frame_error'],rec['full_error'],round(float(recon),4),round(time.monotonic()-t0,1),flush=True)
                with open(f'results/lpilot{model}{lang}.csv','w') as f:
                    c=csv.DictWriter(f,fieldnames=row);c.writeheader();c.writerows(out)
if __name__=='__main__':pilot(sys.argv[1],list(map(int,sys.argv[2:])))
