"""Small exact numerical checks. Never downloads data or the large model."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'native'))
import torch as t
from prefix_check import Small
import swifold as s

@t.inference_mode()
def suite():
    t.set_num_threads(1);t.set_num_interop_threads(1)
    t.manual_seed(621)
    for n,d in ((28,32),(130,32),(130,56)):
        X=t.randn(n,d);Y=t.randn(n,9)
        for alpha in (.005,.05,.5):
            mat,b=s.dense(X,Y,alpha)
            x=X.double()-X.double().mean(0);y=Y.double()-Y.double().mean(0)
            gram=x.T@x
            beta=alpha*x.square().sum()/n
            optimum=t.linalg.solve(gram+beta*t.eye(d,dtype=t.double),x.T@y)
            err=s.error(mat.T,optimum)
            assert err<1.e-4,err
            assert s.error((X@mat.T+b).mean(0),Y.mean(0))<1.e-4
    m=Small(.52)
    train=t.randint(0,len(m.E),(3,24));val=t.randint(0,len(m.E),(2,24))
    noise=t.randint(0,len(m.E),(3,24));q=t.randint(0,len(m.E),(3,24))
    for k in (5,8):
        choices,meta,scores=s.select(m,train,noise,val,k)
        obs,h,first=s.prepare(m,train,k)
        maximum=0.
        for f,rule in s.grid(m,obs,h,k):
            if f=='reference':continue
            expected=s.evaluate_rule(m,obs,first,rule)
            actual=s.Deploy(m,rule)(train)
            maximum=max(maximum,s.error(actual,expected))
            assert s.error(actual[:,0],first[10])<1e-4
        stats,diag=s.evaluate(m,q,k,choices,bs=2)
        assert len(stats)==13 and all(z.shape==(3,23,4) for z in stats.values())
        assert maximum<1.e-4
        altered=q.clone();altered[:,12:]=(altered[:,12:]+9)%len(m.E)
        for key in ('projection','compact','branches','fixed','joint'):
            fn=s.Deploy(m,choices[key])
            assert s.error(fn(q)[:,:12],fn(altered)[:,:12])<1.e-6
        print(k,'ok',len(scores),'validation methods',len(stats),'test methods','max relative',maximum,flush=True)
        s.benchmark(m,val,k,choices,trials=1)
    print('passed all',flush=True)
if __name__=='__main__':suite()
