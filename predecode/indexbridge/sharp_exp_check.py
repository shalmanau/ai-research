"""Finite independent checks of the TV list and both certificates. Standard Python."""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import itertools as it
import json
import random
import math
from sharp_exp import choose,lower,upper,table
R=random.Random(9261026)

def laws(v,m):
    if v==1:
        yield (m,);return
    for i in range(m+1):
        for row in laws(v-1,m-i):yield (i,)+row

def exact_activation(r,b,d):
    return math.comb(r,b)*sum((-1)**i*math.comb(b,i)/(1+d*(r-b+i)) for i in range(b+1))

def lower_exact():
    cases=0
    for v in range(3,14):
        m=v-1
        for d in (F(1,20),F(1,60),F(1,1000)):
            for a in (F(1),F(11,10),F(5),F(100)):
                if m*a*d>=1:continue
                h=1-m*a*d
                for K in range(1,v-1):
                    k=K-1
                    out=lower(v,K,d,a)
                    want=h*exact_activation(m,K,d)+m*a*d*exact_activation(m-1,K,d)
                    assert want==out["first_probability"]
                    # Direct expansion before changing T,z to T-a*z,z.
                    val=F(0)
                    for i in range(k+1):
                        us=1+d*(m-1-k+i)
                        uz=1-a*d+d*(m-1-k-i*a)
                        val+=(-1)**i*math.comb(k,i)/(us*(uz+a*us))
                    assert val*m*a*d*h*math.comb(m-1,k)==out['second_probability']
                    assert out["total"]<=upper(v,K,d,F(1,10))['total']
                    cases+=1
    return cases

def integral(terms,limit):
    # Integral of a product of affine functions over [0,limit].
    co=[F(1)]
    for a,b in terms:
        co=[a*x+b*y for x,y in zip(co+[0],[0]+co)]
    return sum(c*limit**(r+1)/(r+1) for r,c in enumerate(co))

def weights(q,W):
    if not any(q[i] for i in W):return {i:F(1,len(W)) for i in W}
    end=1/max(q[i] for i in W)
    return {i:q[i]*integral([(F(1),-q[j]) for j in W if i!=j],end) for i in W}

def rescue(q,j,W,d,eta):
    # Integrate at x=z/T, not at y=z/(T+z) as in proof.
    if q[j]==0 or q[j]==1:return F(0)
    den=q[j]*(1-eta)-d
    cuts=[d/q[r] for r in W if r!=j and q[r]]
    if den>0:cuts.append((d+eta*q[j])/den)
    a=1-q[j]
    # Substitute u=x/(1+a*x), denominator cancels.
    end=1/a if not cuts else min(cuts)/(1+a*min(cuts))
    terms=[(d,-q[r]-a*d) for r in W if r!=j]
    return q[j]*a*integral(terms,end)/d**len(W)

def weights_exact():
    all_sets=equal=integrated=zero=0
    for v,m in ((3,5),(4,5),(5,4),(6,3),(7,2)):
        for law in laws(v,m):
            q=[F(x,m) for x in law]
            for K in range(2,v):
                k=K-1
                for W in it.combinations(range(v),K):
                    w=weights(q,W)
                    assert sum(w.values())==1 and min(w.values())>=0
                    a={i:F(k-1,k*(k+1))+w[i]/k for i in W}
                    assert min(a.values())>=0 and sum(a.values())==1
                    for i in W:
                        assert a[i]+sum(w[j] for j in W if j!=i)/k==F(2,k+1)
                        equal+=1
                    all_sets+=1
                    if not any(q[i] for i in W):zero+=1
                    for d,e in ((F(1,10),F(1,5)),(F(1,100),F(1,60))):
                        frac={j:rescue(q,j,W,d,e) for j in W}
                        chi=(1-d-e)**(-k-2)
                        for j in W:
                            assert 0<=frac[j]<=chi*(w[j]+e*q[j]/d)
                            integrated+=1
                        for i in W:
                            direct=a[i]+sum(frac[j] for j in W if j!=i)/k
                            cap=chi*(F(2,k+1)+e*(sum(q[j] for j in W if j!=i))/(k*d))
                            assert direct<=cap
    return dict(subsets=all_sets,balancing_equalities=equal,integrated_reservations=integrated,all_zero=zero)

def clocks(v):return [R.expovariate(1) for _ in range(v)]

def lower_tapes():
    reports=[]
    for v,d,a,K in ((6,.09,1,1),(9,.095,1,2),(11,.065,1.3,3),(13,.05,1.25,4)):
        m=v-1;k=K-1
        q=[a*d]*m+[1-m*a*d]
        first=second=0;n=24000;paircount=0
        for _ in range(n):
            e=clocks(v)
            order=sorted(range(v),key=lambda i:e[i]/q[i]);j,l=order[:2]
            t=e[j]/q[j];u=e[l]/q[l]
            A={i for i in range(m) if i!=j and e[i]<(q[i]+d)*t}
            test1=len(A)==K
            test2=(j!=m and l==m and t>a*(u-t) and len(A)==k and
                   all(e[i]>=(q[i]+d)*u for i in range(m) if i not in A and i!=j))
            if not (test1 or test2):continue
            first+=test1;second+=test2
            counts=Counter()
            for donor,receiver in it.permutations(range(m),2):
                p=q.copy();p[donor]-=d;p[receiver]+=d
                i=min((i for i in range(v) if p[i]),key=lambda i:e[i]/p[i])
                counts[i]+=1;paircount+=1
            floor=m-2 if test1 else min(m-2,m-K)
            assert len(counts)>K
            assert sum(sorted(counts.values(),reverse=True)[K:])>=floor
            assert all(counts[i]>=floor for i in A|{j})
            if test2:assert counts[m]>=floor
        want=lower(v,K,d,a)
        report=dict(V=v,K=K,a=a,delta=d,trials=n,target_replays=paircount)
        for key,x in (("first",first),("second",second)):
            expected=want[key+"_probability"]
            z=abs(x-n*expected)/(n*expected*(1-expected))**.5
            assert z<5
            report[key]=dict(found=x,expected_count=expected*n,abs_z=z)
        reports.append(report)
    return reports

def law(v):
    x=[0 if R.random()<.30 else R.expovariate(1) for _ in range(v)]
    if not sum(x):x[R.randrange(v)]=1
    return [t/sum(x) for t in x]

def upper_tapes():
    stats=Counter()
    for trial in range(150000):
        v=R.randrange(3,12)
        K=R.randrange(2,v);k=K-1;d=R.choice((.025,.075,.15,.225))
        eta=d*math.sqrt(v)
        q=law(v)
        if trial%3==0:
            dst=R.randrange(v)
            src=R.choice([i for i in range(v) if q[i]])
            amount=min(d,q[src])
            p=q.copy();p[src]-=amount;p[dst]+=amount
        else:
            r=law(v)
            diff=sum(max(x-y,0) for x,y in zip(r,q))
            f=min(d/diff,1) if diff else 0
            p=[a*(1-f)+b*f for a,b in zip(q,r)]
        assert sum(max(x-y,0) for x,y in zip(p,q))<=d+1e-12
        e=clocks(v)
        out=choose(q,e,K,d,R)
        order=sorted((r for r in range(v) if q[r]),key=lambda r:e[r]/q[r])
        j=order[0]
        l=order[1] if len(order)>1 else None
        i=min((r for r in range(v) if p[r]),key=lambda r:e[r]/p[r])
        s=e[i]/p[i];t=e[j]/q[j]
        protect=(l is not None and (q[j]*(1-eta)-d)*e[l]/q[l]<=e[j])
        assert len(set(out))==K and min(out)>=0 and max(out)<v and j in out
        if protect:assert l in out
        stats["trials"]+=1
        if i in out:continue
        stats["misses"]+=1
        if s<=t:
            A={r for r in range(v) if r!=j and e[r]<(q[r]+d)*t}
            assert i in A and e[i]-q[i]*t<=(p[i]-q[i])*t+1e-12
            if len(A)==k+1 and (not protect or l in A):
                stats["baseline_or_replaced"]+=1
            elif len(A)==k and protect and l not in A:
                stats["reservation"]+=1
            else:
                assert len(A)>=k+2 or (len(A)==k+1 and protect and l not in A)
                stats["overflow"]+=1
        else:
            assert e[j]<q[j]*s and p[j]<q[j]
            free=set(out)-{j}
            if protect:
                assert l!=i and e[l]/q[l]<(e[i]/q[i] if q[i] else float("inf"))
                free.remove(l)
                stats["late_reserved"]+=1
            else:
                assert p[i]-q[i]>eta*p[i]-1e-12
                stats["late_unreserved"]+=1
            assert len(free)==k-int(protect)
            assert all(e[r]<(q[r]+d)*s+1e-12 for r in free)
    return stats

if __name__=="__main__":
    report={}
    for fn in (lower_exact,weights_exact,lower_tapes,upper_tapes):
        report[fn.__name__]=fn()
        print(fn.__name__,report[fn.__name__])
    report['asymptotic_sandwiches']=len(list(table()))
    Path("sharp_exp_check.json").write_text(json.dumps(report,indent=2))
