from corpora import *
from pilot import views
from blocks import *
def compare(d=3,seed=8619):
    t0=time.monotonic()
    x,y,v=views('har')
    n=x.shape[1]//d
    rng=np.random.default_rng(seed)
    perm=rng.permutation(n);q=rot(n,d,rng)
    true=np.argsort(perm)
    a=moments(x,d);b=moments(change_basis(y,perm,q),d)
    A=transform(a[0],d);B=transform(b[0],d)
    for mode in ('coarse','fine','both','joint'):
        pi,P=align(A,B,mode)
        print(d,mode,'mapping',float((pi==true).mean()),flush=True)
    for mode in ('oracle','coarse','both','joint'):
        pi=true if mode=='oracle' else align(A,B,mode)[0]
        acc=pi==true;Q=permute(B,pi);tb=(None,)+tuple(z[pi] for z in b[1:])
        for sel in ((0,),(1,),(2,),(0,1,2)):
            Z,r,Y=relay([A[j] for j in sel],[Q[j] for j in sel])
            U=project(Z,a,tb);V=project(Z,a,tb,True)
            est=change_basis(change_basis(v,perm,q),pi,U.transpose(0,2,1))
            delta=np.sqrt(np.sum((est-v)**2)/np.sum(v*v))
            accsign=np.mean(np.sum(U*q[pi],axis=(1,2))>0)
            print(d,mode,sel,'spec',round(r,4),'wires',round(float(acc.mean()),3),'sign',round(float(accsign),3),'error',
                np.round([error(project(Y,a,tb)[acc],q[pi][acc]),error(U[acc],q[pi][acc]),error(V[acc],q[pi][acc]),delta],4),round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    for d in [1,3]:compare(d)
