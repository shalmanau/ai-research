"""Independent identities for AO, run from project root. Tiny causal branches, no weight access."""
from pathlib import Path
import os,sys
from hashlib import sha256
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch as t
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'native'))
import multistep as ms


def coeffs(C):
    k,B,_=C.shape;n=k*B
    I=t.eye(n,dtype=C.dtype)
    inc=I+t.stack([t.stack([C[i,b,j] if a==b else C[i,b,j]*0
                           for j in range(k) for a in range(B)]) for i in range(k) for b in range(B)])
    M=inc.cumsum(0)
    # Rows of X are [Y0, X1,...,Xn] with Xj=Y(j-1)+u_j.
    zeros=t.zeros((1,n),dtype=C.dtype)
    ones=t.ones((n+1,1),dtype=C.dtype)
    raw=t.cat([ones,t.cat([zeros,I+t.cat([zeros,M[:-1]],dim=0)])],dim=1)
    target=t.cat([ones,t.cat([zeros,M])],dim=1)
    alpha=t.linalg.solve_triangular(raw.T,target.T,upper=True,unitriangular=True).T
    assert t.allclose(alpha.sum(1),ones.flatten(),atol=1.e-10,rtol=0.)
    return alpha,M


class Tiny:
    L=10;core=2
    def __init__(self):
        self.W=t.randn(4,11,11,dtype=t.float64)*.08
    def branch(self,x,b):
        n=t.arange(1,x.shape[1]+1,dtype=x.dtype)[None,:,None]
        return t.tanh((x+.1*x.cumsum(1)/n)@self.W[b])*.3
    def step(self,x,anchor,i):
        for b in range(4):x=x+self.branch(x,b)
        return x
    def start(self,x,k):
        p=x[:,:1]
        for i in range(self.L-k):p=self.step(p,None,i)
        return t.cat([p,x[:,1:]],1)


def dense(m,x,C):
    k,B,_=C.shape
    alpha,_=coeffs(C)
    x=m.start(x,k);raw=[x[:,1:]]
    for j in range(k*B):
        y=x+m.branch(x,j%B)
        raw.append(y[:,1:])
        x=t.cat([y[:,:1],t.einsum('t,tbnd->bnd',alpha[j+1,:j+2],t.stack(raw))],1)
    return x


def switch(m,x,C):
    """Keep inputs until midway, then future sums. No persistent storage of the current output."""
    k,B,_=C.shape
    x=m.start(x,k);buffers=[[] for _ in range(B)];h=k//2
    peak=0
    for i in range(k):
        for b in range(B):
            u=m.branch(x,b);v=u[:,1:];buf=buffers[b];y=x+u
            if i<h:
                corr=sum((C[i,b,j]*w for j,w in enumerate(buf)),start=C[i,b,i]*v)
                buf.append(v)
            else:
                if i==h:
                    buf=[sum((C[j,b,a]*w for a,w in enumerate(buf)),start=C[j,b,i]*v)
                         for j in range(i,k)]
                else:
                    buf=[w+C[j,b,i]*v for j,w in enumerate(buf,start=i)]
                corr=buf.pop(0)
            buffers[b]=buf
            peak=max(peak,sum(map(len,buffers)))
            x=t.cat([y[:,:1],y[:,1:]+corr],1)
    assert peak==h*B
    return x


def basis(C,j):
    # Orthonormal rows spanning future dependence on the first j inputs.
    H=C[j:,:j]
    if min(H.shape)==0:return C.new_empty((0,j))
    U,S,V=t.linalg.svd(H,full_matrices=False)
    return V[S>S.max()*1.e-12]


def compact(m,x,C):
    k,B,_=C.shape
    x=m.start(x,k)
    Z=[x.new_empty((0,x[:,1:].numel())) for _ in range(B)]
    ranks=[];peak=0
    for i in range(k):
        for b in range(B):
            u=m.branch(x,b);v=u[:,1:].flatten()
            y=x+u
            c=C[:,b,:];a=basis(c,i);nxt=basis(c,i+1)
            corr=(c[i,:i]@a.T)@Z[b]+c[i,i]*v
            Z[b]=(nxt[:,:i]@a.T)@Z[b]+nxt[:,i:i+1]*v
            x=t.cat([y[:,:1],y[:,1:]+corr.reshape_as(y[:,1:])],1)
            peak=max(peak,sum(len(z) for z in Z))
        ranks.append([len(z) for z in Z])
    return x,peak,np.array(ranks)


def check(C,desc,order):
    k=len(C);B=C.shape[1]
    m=Tiny();x=t.randn(2,9,11,dtype=C.dtype)
    g=t.randn_like(x)
    a=C.detach().clone().requires_grad_()
    target=ms.execute_history(m,x,a,True,True,order)
    grad=t.autograd.grad((g*target).sum(),a)[0]
    errors=[];derrs=[]
    allowed=t.tril(t.ones(k,k,dtype=t.bool)).triu(1-order)[:,None,:].expand_as(C)
    for f in (dense,switch):
        out=f(m,x,a)
        delta=t.autograd.grad((g*out).sum(),a)[0]-grad
        errors.append(float(t.max((out-target).abs()).detach()))
        derrs.append(float(t.max(delta[allowed].abs())))
    with t.no_grad():
        final,peak,r=compact(m,x,C)
        errors.append(float(t.max((final-target).abs())))
        alpha,M=coeffs(C)
        tri=t.tril_indices(len(alpha),len(alpha));weights=alpha[tri[0],tri[1]]
        print(desc,'k',k,'order',order,'memory',peak,'per branch',r.max(0).tolist(),
              'negative DWA',int((weights< -1.e-10).sum()),'out errors',' '.join(f'{v:.2g}' for v in errors),
              'max grad error',f'{max(derrs):.2g}')
        if desc=='trained':
            print('ranks after each step',r.tolist())
            print('central singular values',t.linalg.svdvals(C[k//2:,:,:k//2].transpose(0,1)).tolist())
            print('corrections sign/count',int((C<0).sum()),int((C>0).sum()),'final M<0',int((M[-1]<0).sum()))
            print('final M per branch',M[-1].view(k,B).sum(0).tolist())
            print('C squared mass by lag',[float(t.diagonal(C,-j,0,2).square().sum()/C.square().sum()) for j in range(k)])
            with t.enable_grad():
                first=ms.execute_history(m,x,a,True,True,order)[:,:1].sum()
                g0=t.autograd.grad(first,a)[0].abs().max()
                assert g0==0.
                print('first-token max grad of coefficients',float(g0))
    assert max(errors+derrs)<1.e-9
    return peak


def main():
    t.manual_seed(810);t.set_num_threads(1)
    # Process-local replacement of one function, no checkpoint or code writes.
    ms.addend=lambda m,x,b:m.branch(x,b)
    for k in (4,7,8):
        for order in sorted({1,2,4,k}):
            w=t.randn(4,sum(ms.segments(k,order)),dtype=t.float64)*.2
            C=ms.convert(w,k,order)
            assert check(C,'random',order)==4*min(k//2,order-1)
        time=t.arange(k)
        C=.5**(time[:,None]-time[None,:]).double().clamp(min=0)
        C=t.tril(C)[:,None,:].repeat(1,4,1)*.25
        assert check(C,'geometric',k)==4
    path=ROOT/'reports/native/history/8-8-noise-24.npz'
    if path.exists():
        print(path.name,'sha256',sha256(path.read_bytes()).hexdigest())
        with np.load(path) as a:C=t.tensor(a['table'],dtype=t.float64)
        assert C.shape==(8,4,8)
        check(C,'trained',8)
    else:print('Optional learned table absent')


if __name__=='__main__':main()
