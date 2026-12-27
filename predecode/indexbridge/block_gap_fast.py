"""Dyadic sliding maximum implementation of the plain copy transducer."""
from collections import deque
from fractions import Fraction as F
from block_gap import Master, keep


class FastCopy(Master):
    def __init__(self,x):
        super().__init__(x)

    def _advance(self,j,table,a):
        assert self.plain
        A,m=self.A[j],self.m
        skip=[0]*m
        out={}
        for (i,u),w in table.items():
            assert u is None
            if i<m and self.x[i]==a:
                keep(out,(i+1,None),w)
            else:
                keep(out,(i,None),w/A)
                if i<m:
                    keep(out,(i+1,None),w/A)
                    skip[i]=w
        if not j:
            # Geometric weight, sending every mismatch only to its nearest match.
            pending=F(0)
            for k,token in enumerate(self.x):
                if token==a:
                    if pending:
                        keep(out,(k+1,None),pending)
                    pending=F(0)
                else:
                    pending=max(pending,skip[k])/A
            return out
        width=1
        while width<m:
            f=self.gaps[width]/A
            active=deque()
            for k in range(width,m):
                bound=k-2*width+1
                while active and active[0]<bound:
                    active.popleft()
                i=k-width
                if skip[i]:
                    while active and skip[active[-1]]<=skip[i]:
                        active.pop()
                    active.append(i)
                if self.x[k]==a and active:
                    keep(out,(k+1,None),skip[active[0]]*f)
            width*=2
        return out
