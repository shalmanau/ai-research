"""Independent constructive codec. Only the lab director's statement was consulted."""
from math import comb


def count(n):
    return comb(2*n+2,n+1)//(n+2)


def extension_count(side,x,y):
    # Number of paths staying in x<=y from (x,y) to (side,side).
    return comb(2*side-x-y,side-y)-(comb(2*side-x-y,side-y-1) if side>y else 0)


def rank(e):
    n=len(e)
    assert all(i<=z<=n for i,z in enumerate(e))
    assert all(x<=y for x,y in zip(e,e[1:]))
    m=n+1
    x=y=idnum=0
    for goal in [0]+[n-v for v in reversed(e)]:
        while x<goal:
            idnum+=extension_count(m,x,y+1)
            x+=1
        y+=1
    return idnum


def unrank(n,idnum):
    if not 0<=idnum<count(n):
        raise ValueError('unused codeword')
    m=n+1
    x=y=0
    out=[]
    while y<m:
        first=extension_count(m,x,y+1)
        if idnum<first:
            out.append(x)
            y+=1
        else:
            idnum-=first
            x+=1
    assert out[0]==0 and idnum==0
    return tuple(n-v for v in reversed(out[1:]))


def instance(e,k):
    n=len(e)
    x=[0]
    for j in range(1,n):x.append(x[-1]+int(e[j]>max(j,e[j-1])))
    rs=[]
    lo,slack,r=1,0,0
    for i in range(n):
        while r<n and e[r]<=i:
            r+=1
        rs.append(r)
        if r<=i:
            lo=max(lo,x[min(n-1,i+1)]-x[r]+1)
        if r:
            slack=max(slack,x[r-1]-x[max(i-k,0)])
    return lo,slack,x,rs


def release(e,k,R,T):
    lo,slack,x,rs=instance(e,k)
    if T<lo or T>R-slack:
        return None
    n=len(e)
    A=[max(x[min(i+1,n-1)],T+x[r-1] if r else 0) for i,r in enumerate(rs)]
    B=x[1:]+[A[-1]]
    assert all(A[i]-x[max(0,i-k)]<=R for i in range(n))
    w=[A[i]-x[i] for i in range(n)]
    v=[A[i]-x[i+1] for i in range(n-1)]
    return w,v


def reconstruct(w,v,T):
    e=[]
    for a in range(len(w)):
        u=w[a]
        i=a
        while u<T and i+1<len(w):
            i+=1
            u+=w[i]-v[i-1]
        e.append(i if u>=T else len(w))
    return tuple(e)


if __name__=='__main__':
    total=0
    for n in range(1,9):
        for i in range(count(n)):
            e=unrank(n,i)
            assert rank(e)==i
            for k in range(1,n+1):
                T,slack,x,rs=instance(e,k)
                w,v=release(e,k,T+slack,T)
                assert reconstruct(w,v,T)==e
                total+=1
    print('Independent rank and minimum count release checks',total)
