"""Blind E7/E8 falsification. No access to other implementations."""
from itertools import combinations_with_replacement
from math import comb
from collections import defaultdict


def tables(n):
    def rec(prefix):
        i=len(prefix)
        if i==n:
            yield tuple(prefix)
            return
        for e in range(max(i,prefix[-1] if prefix else 0),n+1):
            yield from rec(prefix+[e])
    return rec([])


def criterion(e,k):
    n=len(e)
    x=[0]
    for j in range(1,n): x.append(x[-1]+int(e[j]>max(j,e[j-1])))
    r=0
    a=b=c=0
    for t in range(n):
        while r<n and e[r]<=t:
            r+=1
        p,q=min(t+1,n-1),max(0,t-k)
        if r<=t: a=max(a,x[p]-x[r])
        if r>0: b=max(b,x[r-1]-x[q])
        c=max(c,x[p]-x[q])
    return a,b,c


def brute_strings(H,k,R):
    n=H-k+1
    # Enumerate every empirical distribution directly from the binary strings.
    values=[]
    for mask in range(1<<H):
        w=[int(((mask>>j)&((1<<k)-1))==((1<<k)-1)) for j in range(n)]
        v=[w[i]*w[i+1] for i in range(n-1)]
        values.append(tuple(w+v))
    images=[set() for _ in range(R)]
    num=0
    for sample in combinations_with_replacement(values,R):
        num+=1
        allcounts=list(map(sum,zip(*sample)))
        w,v=allcounts[:n],allcounts[n:]
        # Use the interval upper endpoint directly in (w,v).
        for T in range(1,R+1):
            e=[]
            for a in range(n):
                u=w[a]
                b=a
                while b+1<n and u<T:
                    b+=1
                    u+=w[b]-v[b-1]
                e.append(b if u>=T else n)
            images[T-1].add(tuple(e))
    return num,images


def brute_difference(e,k):
    # All pair constraints independently, without using the minimal-gap argument.
    # Variables are x_j=B_(j-1), z_i=A_i. Translation sets x_0=0.
    n=len(e)
    # Each edge says end ≤ start + C, where C = c + c_R R + c_T T.
    edges=[]
    for j in range(1,n):
        edges.extend([(j,j-1,0,0,0),(n+j,n+j-1,0,0,0),(n+j-1,j,0,0,0)])
    for i in range(n):
        edges.append((n+i,0,0,0,0))
        edges.append((max(0,i-k),n+i,0,1,0))
    for a in range(n):
        for b in range(a,n):
            if b>=e[a]:edges.append((n+b,a,0,0,-1))
            else:edges.append((a,n+b,-1,0,1))
    def solve(R,T):
        dist=[0]*(2*n)
        for _ in range(2*n):
            moved=False
            for i,j,c,r,t in edges:
                candidate=dist[i]+c+r*R+t*T
                if candidate<dist[j]:
                    moved=True
                    dist[j]=candidate
            if not moved:return True
        return False
    return solve


if __name__=='__main__':
    total=0
    cases=0
    for H in range(1,6):
        for k in range(1,H+1):
            n=H-k+1
            base={e:criterion(e,k) for e in tables(n)}
            for R in range(1,5):
                num,images=brute_strings(H,k,R)
                total+=num
                for T,image in enumerate(images,1):
                    predicted={e for e,(a,b,c) in base.items() if T>=1+a and R-T>=b and R>=c}
                    assert image==predicted,(H,k,R,T,image^predicted)
                    cases+=1
    print('Exact multisets H<=5, R<=4',total,'cases',cases,flush=True)
    total=0
    for n in range(1,7):
        for e in tables(n):
            for k in range(1,n+1):
                solve=brute_difference(e,k)
                a,b,c=criterion(e,k)
                for R in range(1,7):
                    for T in range(1,R+1):
                        assert solve(R,T)==(T>=a+1 and R-T>=b and R>=c),(e,k,R,T)
                        total+=1
    print('Independent difference systems n<=6,k<=n,R<=6',total,flush=True)
    total=0
    for n in range(1,11):
        tt=list(tables(n))
        assert len(tt)==comb(2*n+2,n+1)//(n+2)
        for k in range(1,n+1):
            K=min(k,n-1)
            g=max(K-1,0)
            h=n//2
            all_abc=[criterion(e,k) for e in tt]
            aa,bb,cc=[max(z) for z in zip(*all_abc)]
            assert (aa,bb)==(h,g),(n,k,aa,bb,h,g)
            assert cc<=1+h+g
            remap=max(max(c,a+b+1) for a,b,c in all_abc)
            assert remap==1+max(h,K,(n+K-2)//2),(n,k,remap)
            total+=len(tt)
        print('n',n,'tables',len(tt),'all k OK',flush=True)
    print('Universal and adaptive bounds n<=10, k<=n',total)
