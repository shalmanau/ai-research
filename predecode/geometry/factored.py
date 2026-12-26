"""Same two-sided channel alignment as geometry.blocks.relay, without explicit Kronecker arrays."""
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
from blocks import polar

class Factored:
    def __init__(self,aa,bb):
        n,_,d,_=aa[0].shape
        self.n,self.d=n,d
        self.size=n*d*d
        l=np.zeros((n,d,d),'f');r=np.zeros_like(l)
        self.pairs=[]
        for a,b in zip(aa,bb):
            a=a.copy();b=b.copy();ix=np.arange(n)
            a[ix,ix]=0;b[ix,ix]=0
            a/=np.sqrt((a*a).sum()/n);b/=np.sqrt((b*b).sum()/n)
            l+=np.einsum('ijab,ijcb->iac',a,a)
            r+=np.einsum('ijab,ijcb->iac',b,b)
            self.pairs.append((a,b.swapaxes(2,3)))
        u,self.P=np.linalg.eigh(l);v,self.Q=np.linalg.eigh(r)
        self.factor=1./np.sqrt(np.maximum(.5*(u[:,:,None]+v[:,None,:]),1e-6))
    def whiten(self,x):
        z=x.reshape(self.n,self.d,self.d)
        t=(self.P.swapaxes(1,2)@z@self.Q)*self.factor
        return self.P@t@self.Q.swapaxes(1,2)
    def act(self,x):
        z=x.reshape(self.n,self.d,self.d)
        out=np.zeros_like(z)
        for a,bt in self.pairs:out+=((a@z[None])@bt).sum(1)
        return out
    def top(self,seed):
        op=LinearOperator((self.size,self.size),matvec=lambda x:self.whiten(self.act(self.whiten(x))).ravel(),dtype='f')
        vals,eig=eigsh(op,k=1,which='LA',tol=3e-6,maxiter=300,
                       v0=np.random.default_rng(seed).normal(size=self.size).astype('f'))
        return self.whiten(eig[:,0]),float(vals[0])

def factored_relay(aa,bb,steps=12,weight='global',drop_diag=True,seed=810):
    assert weight=='global' and drop_diag
    f=Factored(aa,bb);z,val=f.top(seed)
    q=polar(z);u=q
    for _ in range(steps):u=polar(f.act(u))
    return u,val,q

def check():
    from blocks import coordinates,relay
    g=np.random.default_rng(744123)
    for n,d in [(6,4),(12,4),(8,8),(5,16)]:
        def make():
            m=g.normal(size=(n,n,d,d)).astype('f')
            return .5*(m+m.transpose(1,0,3,2))
        a=[make() for _ in range(2)]
        q=polar(g.normal(size=(n,d,d)).astype('f'))
        b=[q[:,None].swapaxes(-1,-2)@m@q[None]+.01*make() for m in a]
        w,h=coordinates(a,b)
        f=Factored(a,b)
        z=g.normal(size=n*d*d).astype('f')
        np.testing.assert_allclose(f.act(z).ravel(),w@z,rtol=3e-5,atol=2e-6)
        u,v=np.linalg.eigh(h)
        whitener=(v*(1/np.sqrt(u))[:,None,:])@v.swapaxes(-1,-2)
        ref=(whitener@z.reshape(n,-1,1)).ravel()
        np.testing.assert_allclose(f.whiten(z).ravel(),ref,rtol=5.e-5,atol=1.5e-5)
        U,val,_=relay(a,b)
        V,val2,_=factored_relay(a,b)
        gap=min(np.linalg.norm(U-V),np.linalg.norm(U+V))/np.sqrt(n*d)
        assert abs(val-val2)<1.e-5 and gap<3.e-5
        print(n,d,'top',val,val2,'basis error up to sign',gap,flush=True)
if __name__=='__main__':check()
