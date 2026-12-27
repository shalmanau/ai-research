"""Sharp bounds for a one-slot, proposal-dependent verifier.

All utilities accept fractions.Fraction for exact arithmetic. No model calls,
network access or nonstandard libraries. See review_dh.md for derivations.
"""
from fractions import Fraction as Q
from itertools import product


def tv(p,q):
    assert len(p)==len(q)
    return sum(abs(a-b) for a,b in zip(p,q))/2


def piece(q,z,i):
    a=min(q[i],z[i])
    h=[max(0,u-v) for u,v in zip(z,q)]
    D=sum(h)
    w=(q[i]-a)/D if D else 0
    return tuple((a if j==i else 0)+w*x for j,x in enumerate(h))


def total(q,K):
    return tuple(map(sum,zip(*(piece(q,z,i) for i,z in enumerate(K)))))


def value(v,S):
    return sum(x for x,b in zip(v,S) if b)


def tv_radius_row(p,q,S,i,e):
    """Maximum M_i(z)(S) over all z with TV(z,p)<=e. S is a Boolean mask."""
    if not any(S):return 0
    h=[max(0,x-y) for x,y in zip(p,q)]
    A=value(h,S);B=sum(h)-A
    tau=min(max(0,q[j]-p[j]) for j in range(len(p)) if S[j])
    return mass(A,B,tau,p[i],q[i],e,S[i])


def mass(A,B,tau,p,q,e,inside):
    if not q:return 0
    if inside:
        fear=max(0,B-e)
        return q - (max(0,q-p-e)*fear/(A+fear) if fear else 0)
    H=A+max(0,e-tau)
    if not H:return 0
    G=max(0,B-max(0,p-q)-max(0,e-p))
    d=max(0,q-max(0,p-e))
    return d*H/(G+H)


def witness(p,q,S,i,e):
    """An explicit maximizing row for an event, given a TV budget."""
    out=list(p)
    if not any(S) or all(S) or not q[i]:return tuple(out)
    outside=[k for k in range(len(p)) if not S[k]]
    if S[i]:
        amount=min(e,max(0,q[i]-p[i]))
        for k in outside:
            x=min(amount,max(0,p[k]-q[k]))
            out[k]-=x;out[i]+=x;amount-=x
    else:
        j=min((k for k in range(len(p)) if S[k]),key=lambda k:max(0,q[k]-p[k]))
        x=min(p[i],e)
        out[i]-=x;out[j]+=x
        amount=e-x
        for passno in range(2):
            for k in outside:
                if i==k:continue
                x=min(amount,max(0,out[k]-q[k]) if passno==0 else out[k])
                out[k]-=x;out[j]+=x;amount-=x
    return tuple(out)


def maximum(p,q,budgets):
    """Exact worst TV over independent rows. Exponential in alphabet size."""
    best=0;rows=[tuple(p)]*len(q);event=(False,)*len(q)
    for S in product((False,True),repeat=len(q)):
        if not any(S) or all(S):continue
        z=sum(tv_radius_row(p,q,S,j,e) for j,e in enumerate(budgets))-value(p,S)
        if z>best:
            best=z;event=S
            rows=[witness(p,q,S,j,e) for j,e in enumerate(budgets)]
    return best,event,rows


def sparse_direction(p,q,e,S,u,has_outside):
    """Maximal event excess. p,q,e are restricted to the support of q only.

    S is the event mask on this support. u is its additional p-mass from
    outside that support. has_outside indicates an event containing at least
    one unproposed token, possibly of zero p-mass.
    """
    if not has_outside and not any(S):return 0
    h=[max(0,x-y) for x,y in zip(p,q)]
    A=value(h,S)+u
    B=sum(max(0,y-x) for x,y in zip(p,q))-A
    tau=0 if has_outside else min(max(0,y-x) for x,y,b in zip(p,q,S) if b)
    return sum(mass(A,B,tau,x,y,t,b) for x,y,t,b in zip(p,q,e,S))-value(p,S)-u


def sparse_upper(p,q,e,with_outside=True):
    """Sharp when the unproposed p-mass can be split freely.

    Only the entries indexed by supp(q) are supplied. For a fixed finite
    alphabet this remains an upper bound. The split uses <=2 other symbols.
    """
    D=sum(max(0,y-x) for x,y in zip(p,q))
    h=[max(0,x-y) for x,y in zip(p,q)]
    U=max(0,1-sum(p))
    best=0
    for S in product((False,True),repeat=len(q)):
        best=max(best,sparse_direction(p,q,e,S,0,False))
        if not with_outside:continue
        base=value(h,S)
        pts=[0,U]
        for x,y,b,t in zip(p,q,S,e):
            A=D-t if b else D-max(0,x-y)-max(0,t-x)
            if base<A<base+U:pts.append(A-base)
        best=max([best]+[sparse_direction(p,q,e,S,u,True) for u in pts])
    return best


def hull_upper(q,K):
    """Upper bound valid for the convex hull of all rows K on supp(q)."""
    ids=[i for i,x in enumerate(q) if x]
    dist=[[tv(K[i],K[j]) for j in ids] for i in ids]
    D=max(map(max,dist))
    earliest=min(sum(min(q[j],d) for j,d in zip(ids,row)) for row in dist)
    if len(ids)<len(q) or len(ids)<2:return earliest
    c=sorted(min(x,D) for x in q)
    return min(earliest,sum(c[2:]))


def closest_comparison(q,K,f):
    """For full support, provide the particular K_i used in the dual proof."""
    assert min(q)>0
    order=sorted(range(len(q)),key=lambda k:-f[k])
    for j in order:
        for i,k in enumerate(K):
            if i!=j and k[j]>=q[j]:return i,j
    return order[0],None


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def incompatible(p,q,i,row,eta):
    """Construct an explicit *local-diameter* hull-separation witness.

    row(k,z) must be a nonnegative vector of mass q[k], summing to z on
    common rows. p,q,eta and the outputs of row can all be exact fractions.
    Returns (lower_bound, source, replacement, unit_test_function). The
    i-th kernel is replacement, all others equal source.
    """
    from math import ceil
    n=len(p)
    assert n>=3 and eta>0 and q[i]>0
    u=[x-q[i]*y for x,y in zip(row(i,p),p)]
    A=tuple(int(x>0) for x in u)
    d=value(u,A)
    if not d:return 0,p,p,A
    assert max(p)<1
    best=(-1,None,None,None)
    for j in range(n):
        pos=tuple(Q(int(k==j)) for k in range(n))
        f=list(A);f[j]=(value(p,A)-p[j]*A[j])/(1-p[j])
        N=max(1,ceil((1-p[j])/eta))
        x=pos
        for v in range(N):
            t=Q(v+1,N)
            y=tuple((1-t)*z+t*w for z,w in zip(pos,p))
            sep=dot(f,row(i,y))-dot(f,row(i,x))
            if sep>best[0]:best=(sep,x,y,tuple(f))
            x=y
    return best
