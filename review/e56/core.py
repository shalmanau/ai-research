"""E5/E6 independent integer-arithmetic implementations. No external project dependencies."""
from fractions import Fraction
from math import ceil, floor, inf


def cumulative(w,v):
    assert len(w)==len(v)+1
    s,e=[0],[0]
    for i,x in enumerate(w):
        s.append(s[-1]+x-(v[i-1] if i>0 else 0))
        e.append(e[-1]+x-(v[i] if i<len(v) else 0))
    return s,e


def arrays(s,e):
    return [s[i]-e[i-1] for i in range(1,len(s))],[s[i]-e[i] for i in range(1,len(s)-1)]


def feasible(s,e,k,m):
    assert len(s)==len(e)
    return (s[0]==e[0]==0 and s[-1]==e[-1] and all(s[i]>=s[i-1] and e[i]>=e[i-1]
        and e[i]<=s[i] and s[i]-e[max(0,i-k-1)]<=m for i in range(1,len(s))))


def interval(s,e,k,m,a,b):
    # 0-based a,b. Prefix array index j+1 corresponds to S_j in the memo.
    assert 0<=a<=b<len(s)-1
    lower=max(s[j+1]-e[max(a,j-k)] for j in range(a,b+1))
    upper=min(m,s[b+1]-e[a])
    return lower,upper


def encode(s,e,k,m,active=None):
    """Integer strings via occupancy coloring by residue, with zero padding if requested."""
    if active is None:active=m
    assert 0<=active<=m and feasible(s,e,k,active)
    n=len(s)-1
    x=[[0]*(n+k-1) for _ in range(m)]
    for i in range(n):
        for t in range(e[i],s[i+1]):
            x[t%active][i:i+k]=[1]*k
    return x


def potential(n,arcs,source):
    """Return shortest distances or None for infeasibility. Every node is reachable."""
    d=[inf]*n;d[source]=0
    for _ in range(n):
        moved=False
        for u,v,c in arcs:
            if d[v]>d[u]+c:
                d[v]=d[u]+c;moved=True
        if not moved:
            assert all(x<inf for x in d)
            return d
    return None


def empirical(k,m,bw,bv):
    """Bands in count units. Accept fractions without converting them to floating point."""
    assert m>0 and k>0 and len(bw)==len(bv)+1
    n=len(bw)
    s=[0]+list(range(1,n+1));e=[0]+list(range(n+1,2*n))+[n]
    arcs=[]
    def band(u,v,pair):
        lo,hi=pair
        arcs.extend([(v,u,min(floor(hi),m)),(u,v,-max(0,ceil(lo)))])
    for i in range(1,n+1):
        arcs.extend([(s[i],s[i-1],0),(e[i],e[i-1],0),(s[i],e[i],0)])
        band(s[i],e[i-1],bw[i-1])
        if i<n:band(s[i],e[i],bv[i-1])
    def solve(peak):
        z=potential(2*n,arcs+[(e[max(i-k-1,0)],s[i],peak) for i in range(1,n+1)],0)
        if z is None:return
        a=[z[t] for t in s];b=[z[t] for t in e]
        assert feasible(a,b,k,peak)
        return a,b
    top=solve(m)
    if top is None:return None
    lo=-1;hi=m;bottom=top
    while lo+1<hi:
        test=(lo+hi)//2
        q=solve(test)
        if q is None:lo=test
        else:hi=test;bottom=q
    return (hi,min(m,top[0][-1])),encode(*bottom,k,m,hi),encode(*top,k,m)


def shifted(values):
    residues=sorted({x%1 for x in values})
    t=max(((x-residues[i-1])%1,x) for i,x in enumerate(residues))[1]
    return [floor(x-t)-floor(-t) for x in values]


def rounded(s,e,k,r,endpoints_only):
    """Input coordinates as exact numbers on the R-scaled target domain."""
    assert feasible(s,e,k,r)
    n=len(s)-1
    if not endpoints_only or n==1:
        z=shifted(s+e[1:-1])
        a=z[:n+1];b=[0]+z[n+1:]+[a[-1]]
    elif n==2:
        x,y=arrays(s,e)[0]
        d=Fraction(2,3)
        t=ceil(s[-1]-d)
        a=[0,min(floor(x+d),t),t]
        b=[0,t-min(floor(y+d),t),t]
    else:
        z=shifted([0]+s[2:]+e[1:-2])
        a=[0,0]+z[1:n];b=[0]+z[n:]+[0,a[-1]]
        a[1]=max(b[1],min(a[2],round(s[1])))
        b[-2]=max(b[-3],min(a[-2],a[-1]-round(s[-1]-e[-2])))
    assert feasible(a,b,k,r)
    return a,b


def objective(s,e,k,r,only):
    n=len(s)-1
    vals=[] if only else sum(arrays(s,e),[])
    for a in range(n):
        for b in range(a,n):
            vals.extend(interval(s,e,k,r,a,b))
    return vals


def witness(n,r,k,only):
    if not only or n==1:
        d=Fraction(1,2*n)
        s,e=cumulative([1+d]*n,[1-d]*(n-1))
        cost=1-d
    elif n==2:
        s,e=cumulative([Fraction(1,3)]*2,[0])
        cost=Fraction(2,3)
    else:
        d=Fraction(1,2*n-2)
        s=[0,1]+[1+(2*i-1)*d for i in range(1,n)]
        e=[0]+[(2*i+2)*d for i in range(n-2)]+[1,s[-1]]
        cost=1-d
    assert feasible(s,e,k,r)
    return s,e,cost
