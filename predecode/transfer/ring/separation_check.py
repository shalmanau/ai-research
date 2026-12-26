"""Enumerate the communication cuts and verify both constructive upper bounds."""
from itertools import permutations
from random import Random
from math import isclose
import sys


def sums(bits):
    out=[0]
    for b in bits:
        out += [x+b for x in out]
    return out


def evaluate(order, d, x, row, mod=None):
    """Recursive local circuit. No direct access to leaf values past the first layer."""
    width=1 << order.index(d)
    def recurse(level, i):
        if not level:
            return [x[i%len(x)]]
        a=order[level-1]
        left=recurse(level-1,i)
        right=recurse(level-1,i-a)
        if level<=order.index(d):
            message=left+right
            assert len(message)<=width
            return message
        if a==d:
            assert len(left)==len(right)==width
            z=sum(u*v for u,v in zip(left,right))
        else:
            assert len(left)==len(right)==1
            z=left[0]+right[0]
        return [z if mod is None else z%mod]
    return recurse(len(order),row)[0]


def verify(stop):
    rng=Random(344)
    orders=cuts=constructed=0
    for depth in range(1,stop+1):
        steps=[1<<j for j in range(depth)]
        N=2**depth+1
        for order in permutations(steps):
            assert sorted(sums(order))==list(range(N-1))
            orders+=1
            for index,d in enumerate(order):
                left=sums(order[:index])
                right=sums(order[index+1:])
                assert len(left)==1<<index
                pairs=[(t+p,t+p+d) for t in right for p in left]
                truth=[(p,p+d) for p in range(N-1) if p&d==0]
                assert sorted(pairs)==truth
                assert sorted(u for pair in pairs for u in pair)==list(range(N-1))
                cuts+=1
                # Check both arithmetic constructions for every order up to depth 5.
                # At depths 6 and 7 check one order in 32, and all cuts above.
                if depth>5 and orders%32:continue
                j=rng.randrange(N)
                x=[rng.uniform(-1,1) for _ in range(N)]
                expected=sum(x[j-p]*x[j-q] for p,q in truth)
                assert isclose(evaluate(order,d,x,j),expected,abs_tol=1e-10)
                K=1 << rng.randrange(1,9)
                x=[rng.randrange(K) for _ in range(N)]
                for _,q in truth:x[j-q]=0
                wanted,flag=rng.choice(truth)
                x[j-flag]=1
                assert evaluate(order,d,x,j,mod=K)==x[j-wanted]
                constructed+=1
    print(f'depth 1..{stop} orders {orders} cuts {cuts} pairs_of_arithmetic_checks {constructed}')


if __name__=='__main__':
    verify(int(sys.argv[1]) if len(sys.argv)>1 else 7)
