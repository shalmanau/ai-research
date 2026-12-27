"""Experimental search over measured cycle orientations for one missing v, R=2."""
from core import potential,feasible,objective,arrays
from fractions import Fraction
from itertools import product


def construction(n,k,missing,signs,r=2):
    # signs[i]=1 means arc S_i -> E_i in the directed Hamiltonian cycle.
    s=[i+1 for i in range(n)];e=[n+i+1 for i in range(n-1)]+[n]
    m=2*n-1
    assert len(signs)==n-1 and signs[missing]
    order=[0]
    for i,up in enumerate(signs):
        if up:order.extend([s[i],e[i]])
    order.append(s[-1])
    for i in reversed(range(n-1)):
        if not signs[i]:order.extend([e[i],s[i]])
    assert sorted(order)==list(range(2*n))
    res=[0]*(2*n)
    for u,v in zip(order,order[1:]):
        res[v]=res[u]+int(u!=s[missing] or v!=e[missing])
    assert res[order[-1]]==m-1
    arcs=[]
    def edge(u,v,b):
        arcs.append((u,v,(b*m+res[u]-res[v])//m))
    for i in range(n):
        edge(s[i],s[i-1] if i>0 else 0,0)
        edge(e[i],e[i-1] if i>0 else 0,0)
        edge(s[i],e[i],0)
        edge(e[i-k-1] if i>k else 0,s[i],r)
    edge(e[missing],s[missing],0)
    # A measured interval crossing a clipping threshold must be targeted on its unclipped side.
    for u,v in zip(order,order[1:]+[0]):
        if 1<=u<=n:edge(v,u,r)
        else:edge(u,v,r)
    d=potential(2*n,arcs,0)
    if d is None:return
    q=lambda i:Fraction(res[i],m)+d[i]
    S=[0]+list(map(q,s));E=[0]+list(map(q,e))
    assert feasible(S,E,k,r)
    assert S[missing+1]==E[missing+1]
    return S,E


def search(n,t,k):
    for vals in product([1,0],repeat=n-2):
        v=vals[:t]+(1,)+vals[t:]
        result=construction(n,k,t,v)
        if result is not None:return ''.join('+' if x else '-' for x in v),result


if __name__=='__main__':
    for n in range(4,11):
        for t in range(1,(n-1)//2+1):
            data=[search(n,t,k) for k in range(1,n)]
            print(n,t,' '.join('X' if z is None else z[0] for z in data),flush=True)
