"""Open-neighbor layout DP for groups of float CNN activations."""
import numpy as np
from arrange import make_address

def solve(signal):
    b,k,n,c=signal.shape
    L=n.bit_length()-1
    assert n==1<<L and L%2==0 and 2<=L<=10
    m=L//2
    x=signal.transpose(0,2,1,3).reshape(b,n,k*c).astype('float64')
    gram=x@x.transpose(0,2,1)
    diag=np.diagonal(gram,axis1=1,axis2=2)
    D=diag[:,None,:]+diag[:,:,None]-2*gram
    ids=np.arange(n)
    f={0:np.zeros((b,1),float)}
    arg={};candidates=[]
    for S in range(1,n):
        q=S.bit_count()
        if q>m:continue
        if q==m and S&1:candidates.append(S)
        js=[j for j in range(L) if S & (1<<j)]
        packed=sum((((ids>>j)&1)<<i) for i,j in enumerate(js))
        perm=np.argsort(packed,kind='stable')
        E=D[:,perm,perm^S].reshape(b,1<<q,-1).sum(-1)
        vals=np.arange(1<<q)
        table=[]
        for i,j in enumerate(js):
            parent=(vals & ((1<<i)-1))|((vals>>(i+1))<<i)
            table.append(f[S^(1<<j)][:,parent]+E[:,vals^(1<<i)])
        computations=np.stack(table,axis=2)
        f[S]=computations.min(2)
        arg[S]=np.asarray(js)[computations.argmin(2)]
    scores=np.stack([f[S].min(1)+f[(n-1)^S].min(1) for S in candidates],axis=1)
    value=scores.min(1)
    first=np.asarray(candidates)[scores.argmin(1)]
    order=np.zeros((b,L),int);sign=np.zeros_like(order)
    for i in range(b):
        for offset,S in ((0,int(first[i])),(m,int(first[i])^(n-1))):
            state=int(f[S][i].argmin())
            for q in reversed(range(m)):
                j=int(arg[S][i,state])
                a=(S&((1<<j)-1)).bit_count()
                order[i,offset+q]=j;sign[i,offset+q]=(state>>a)&1
                S^=1<<j
                state=(state&((1<<a)-1))|((state>>(a+1))<<a)
            assert S==0 and state==0
    return make_address(order,sign),value

def energy(x,route):
    b,k,n,c=x.shape
    w=int(round(n**.5));assert w*w==n
    vals=np.take_along_axis(x,route[:,None,:,None],axis=2).reshape(b,k,w,w,c).astype('float64')
    return sum((np.diff(vals,axis=a)**2).sum((1,2,3,4)) for a in (2,3))
def check():
    from spatial import brute
    rng=np.random.default_rng(625495)
    checks=0
    for L in (2,4,6):
        n=1<<L
        x=rng.integers(0,100,size=(3,16,n,7)).astype('float32');x[1]=0
        x[2,:,1::2]=x[2,:,::2]
        for k in (1,4,16):
            raw=x[:,:k]
            route,loss=solve(raw)
            assert np.array_equal(loss,energy(raw,route))
            for a,v in zip(raw,loss):
                assert brute(a)[0]==v
                checks+=1
    print('float DP vs direct objective and brute force',checks,flush=True)
if __name__=='__main__':check()
