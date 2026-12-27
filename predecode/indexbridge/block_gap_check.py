"""Small independent exhaustive checks for block_gap.py. No datasets required."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from math import log2, log
from pathlib import Path
import random

from block_gap import Master, root_floor, FORECAST_END


def strings(m):
    for k in range(m+1):
        yield from product((0,1), repeat=k)


def omega(b):
    # Independent recursive expansion of the integer description.
    return 1 if b==1 else b.bit_length()+omega(b.bit_length()-1)


def pi(b):
    h = b.bit_length()
    base = F(2, 2**h*h*(h+1))
    smooth = sum(F(3,4*(8**j)*(2**omega(b>>j))) for j in range(h))
    return (31*base+smooth)/32


@lru_cache(maxsize=16384)
def best(z,y,Atag):
    """Exact maximum path weight via unrestricted alignment of two fixed strings."""
    A = abs(Atag)
    if not z:
        return F(1,A**len(y))
    choices = [best(z[:-k],y,Atag) * (pi(k)/A if Atag>0 else F(1,A**k))
               for k in range(1,len(z)+1)]
    if y:
        choices.extend((best(z,y[:-1],Atag)/A,
                      best(z[:-1],y[:-1],Atag)/(1 if z[-1] == y[-1] else A)))
    return max(choices)


def lower(z,y,B,tag,A):
    return max(best(z[:t],y,A if tag else -A)/A**B[t] for t in range(len(z)+1))


def worst(X,Z,P,U,init):
    """Compute learner's actual worst number of mistakes on every ordered subsequence."""
    B = []
    m = len(X)
    for t in range(m+1):
        worst_t = 0
        for mask in range(1<<t):
            state = init
            errors = 0
            for j in range(t):
                if not (mask>>j & 1):
                    continue
                if P(state,X[j]) != Z[j]:
                    errors += 1
                    state = U(state,X[j],Z[j])
            worst_t = max(worst_t,errors)
        B.append(worst_t)
    return B


def check_state(S,errs):
    P = {j:sum(table.values(),F(0)) for j,table in S.experts.items()}
    assert S.errors == sum(errs)
    if S.errors:
        H = sum(S.H.values(), F(0))
        phi = float(P[0])+sum(2**(2-j)*float(P[j])**(S.beta[j][0]/S.beta[j][1])
                               for j in S.tags[1:])+float(H)**(S.gamma[0]/S.gamma[1])/4
        rho=float(S.rho)
        assert log(phi) <= S.errors*log(rho)+2**-20/rho + 1e-12
    else:
        assert all(w == 1 for w in P.values())
    for W in (1,2,7):
        i=0
        calls=0
        while i<len(errs):
            calls+=1
            stop=min(len(errs),i+W)
            while i<stop and not errs[i]:
                i+=1
            i+=1
        assert calls <= (len(errs)+W*S.errors+W)//(W+1)
    return P


def verify(S,y,errs,z,B):
    P = check_state(S,errs)
    for tag in S.tags:
        A = S.A[tag]
        least = lower(z,y,B,tag,A)
        assert P[tag] >= least
        if not tag and S.plain:
            assert max(S.experts[tag].values()) == least
        if not tag:
            assert S.errors <= (5.29 if S.plain else 5.89)*(-log(float(least),A))+1e-10
        else:
            assert S.errors <= (tag-2)/(-log2(S.rho)) + (1+10/A)*(-log2(least)) + 4e-6


def exhaustive():
    cases={}
    mode_settings = {
        'copy':(4,None,None,None),
        'changing_direction':(3,lambda u,x:u^x, lambda u,x,a:x^a,0),
        'remember_key':(3, lambda u,x:u[x],
            lambda u,x,a:(u[0],a) if x else (a,u[1]),(0,1)),
    }
    for mode,(m,P,U,init) in mode_settings.items():
        count = states = max_errors = 0
        for x in strings(m):
            S=Master(x,predict=P,update=U,init=init)
            zs=[(x,[0]*(len(x)+1))] if S.plain else [
                (z,worst(x,z,P,U,init)) for z in product((0,1),repeat=len(x))]
            stack=[(S,(),())]
            while stack:
                base,y,errors=stack.pop()
                for z,B in zs:
                    verify(base,y,errors,z,B)
                    count+=1
                states+=1
                max_errors=max(max_errors,base.errors)
                if len(y)<5:
                    pred=base.forecast()
                    for a in (0,1):
                        stack.append((base.step(a),y+(a,),errors+(a!=pred,)))
        cases[mode]=dict(sources_up_to=m,targets_up_to=5,triples=count,
                         observed_stream_prefixes=states,max_errors=max_errors)
    return cases


def single_deletions():
    count=maxerr=0
    for x in strings(5):
        S=Master(x)
        for t in range(1,len(x)+1):
            for start in range(t):
                for b in range(1,t-start+1):
                    y=x[:start]+x[start+b:t]
                    sub=S
                    for a in y:
                        sub=sub.step(a)
                        if sub.errors:
                            assert sum(sub.H.values()) >= pi(b)
                            assert sub.H[sub.n+b] == pi(b)
                    assert sub.errors <= -log2(pi(b))+3
                    assert sub.errors <= omega(b)+8
                    maxerr=max(maxerr,sub.errors)
                    count+=1
    return dict(sources_up_to=5,prefix_start_length_combinations=count,max_errors=maxerr)


def deb(k):
    """Every binary word occurs at some offset 0..2**k-1, by Eulerian traversal."""
    todo = {j:[1,0] for j in range(1 << (k-1))}
    walk,labels,rev = [0],[],[]
    while walk:
        v=walk[-1]
        if todo[v]:
            t=todo[v].pop()
            walk.append((2*v+t)%len(todo))
            labels.append(t)
        else:
            walk.pop()
            if labels:
                rev.append(labels.pop())
    out=tuple(reversed(rev))
    seq=out+out[:k-1]
    assert len({seq[i:i+k] for i in range(1<<k)}) == 1<<k
    return seq


def adversarial():
    rows=[]
    for k in range(1,8):
        offset = 1<<k
        seq = deb(k)
        x = (0,)*offset+seq
        S = Master(x)
        y = ()
        for _ in range(k):
            a = int(S.forecast()!=1)
            y += (a,)
            S = S.step(a)
        b = offset + next(i for i in range(offset) if seq[i:i+k] == y)
        assert x[b:b+k] == y and S.errors == k and b.bit_length()-1 == k
        assert S.H[k+b] == pi(b)
        check_state(S,(True,)*k)
        rows.append(dict(k=k,source_length=len(x),deleted=b,target=list(y),mistakes=S.errors))
    return rows


def grid_test():
    rng = random.Random(261227)
    for _ in range(500):
        Q=1<<rng.randrange(10)
        l=rng.randrange(1,Q+1)
        p=rng.randrange(1,48)
        num,den=rng.randrange(10**6),rng.randrange(1,10**6)
        num=min(num,den)
        h=root_floor(F(num,den),(l,Q),p)
        v=(num**l) << (p*Q)
        assert h**Q*den**l <= v < (h+1)**Q*den**l
    return 500


def long_case():
    x=(0,1,1)+(0,)*1000+(1,0,1,1,0,1,0,0,1)
    y=x[:3]+x[1003:]
    S = Master(x)
    errs=[]
    for a in y:
        errs.append(int(S.forecast()!=a))
        S=S.step(a)
        if S.errors:
            assert S.H[S.n+1000] == pi(1000)
    check_state(S,errs)
    return dict(source_length=len(x),target_length=len(y),deleted=1000,start=3,
                mistakes=S.errors,mask=errs,integer_upper=int(-log2(pi(1000))+3))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks require asserts enabled')
    out={}
    for name,run in [('exact_roots',grid_test),('all_binary',exhaustive),
                     ('single_deletion',single_deletions),('de_bruijn',adversarial),
                     ('long_case',long_case)]:
        out[name]=run()
        print(name,out[name],flush=True)
    Path('block_gap_check.json').write_text(json.dumps(out,indent=2)+'\n')
