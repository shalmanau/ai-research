"""Optimal guaranteed hit rates and mask for shared exponential clocks. Standard library only."""
import heapq,math,itertools
from fractions import Fraction as F

def cdf(d,k):
    if not (0<=d<=1 and k>=0):raise ValueError((d,k))
    return (1-d)*(1-(d/(1+d))**k)
def weights(d,n):
    if d==1:return [d*0]*n
    return [(1-d)/(1+d)*(d/(1+d))**j for j in range(n)]
def finite(d,k,v):
    """Exact worst case for the rule that lists only tokens with positive q."""
    if v<2 or k<0 or d<0 or d>1:raise ValueError()
    m=v-2
    if k>m:return 1-d
    return (1-d)*(1-math.prod((d*(m-t))/(m+d*(m-t)) for t in range(k)))
def mask(n,d=F(1,3),depth=None):
    """The same tie order at every budget, arbitrary positive integer ranks."""
    if depth is None:depth=n
    if not 0<=d<=1 or n<0 or depth<0:raise ValueError()
    if not n or not depth:return []
    w=weights(d,n)
    # Max heap by exact path probability, then shorter words, then lexical order.
    heap=[];taken=[]
    def add(prefix,i,scale):
        if i>n or len(prefix)>=depth:return
        z=scale*w[i-1]
        heapq.heappush(heap,(-z,len(prefix)+1,prefix+(i,),scale))
    add((),1,1)
    while len(taken)<n:
        neg,length,path,scale=heapq.heappop(heap)
        taken.append((path,-neg))
        add(path[:-1],path[-1]+1,scale)
        add(path,1,-neg)
    return taken
def value(n,d=F(1,3),depth=None):
    return sum(t for path,t in mask(n,d,depth))
def score(tree,d):
    sub=sorted((score(t,d)+1 for t in tree),reverse=True)
    return sum(x*y for x,y in zip(sub,weights(d,len(tree))))
def dv(p,q):return sum(max(a-b,0) for a,b in zip(p,q))
def exact_rank(p,q):
    """P(Y has rank r) for a small vocabulary. Element zero encodes a missing target."""
    n=len(p);out=[0]*(n+1)
    for i,prob in enumerate(p):
        if prob==0:continue
        if q[i]==0:out[0]+=prob;continue
        c=[s*prob/q[i]-t for t,s in zip(p,q) if s*prob>t*q[i]]
        # Exponential race with absorbing rate 1 and one occurrence of each competitor.
        tab={0:prob}
        for pattern in range(1<<len(c)):
            if pattern not in tab:continue
            av=[(u,z) for u,z in enumerate(c) if not pattern>>u&1]
            f=tab[pattern]/(1+sum(z for _,z in av))
            out[pattern.bit_count()+1]+=f
            for u,z in av:
                m=pattern|(1<<u)
                tab[m]=tab.get(m,0)+f*z
    return out
def geometric(p,q,k):
    """Conditional exact probability for the Poisson list that includes duplicates."""
    total=0
    for i,v in enumerate(p):
        if v>0 and q[i]>0:
            s=sum((max(0,(v*b-q[i]*a)/q[i]) for a,b in zip(p,q)),v*0)
            total+=v*(1-(s/(1+s))**k)
    return total
if __name__=='__main__':
    for s in ('1/10','1/4','1/3','1/2','3/4'):
        d=F(s)
        print('TV <=',s,'B(K)',[round(float(cdf(d,k)),7) for k in (1,2,4,8)],
               'accepted(N)',[round(float(value(n,d)),7) for n in (1,2,4,8,16,32)])
        print([path for path,z in mask(8,d)])
