"""Independent checks for the two-place threshold, no model files."""
from fractions import Fraction as F
from collections import Counter
import math,itertools,random,json
from pathlib import Path
from phase_exp import lower,upper,proposal,table,CHI
rng=random.Random(9262016)

def finite():
    cases=0
    for m in range(2,30):
        for a in (F(1,20),F(1,3),F(9,10),F(99,100),F(1)):
            d=a/m;raw=lower(2*m,d)
            assert raw['m']==m
            basic=(1-1/F(m))*a/(1-a) if a<1 else None
            mean=F(0);lost=F(0);bad=F(0)
            for k in range(m+1):
                def exact(offset):
                    return math.comb(m,k)*sum((-1)**i*math.comb(k,i)/(1+offset+d*(m-k+i)) for i in range(k+1))
                p=exact(F(0))
                mean+=k*p
                if k and a<1:lost+=exact(basic)
                if k>=m-1:bad+=p
            assert raw['exception']==bad
            assert raw['retained']==(mean-lost)/m
            assert raw['total']<=d
            cases+=1
    for row in table():
        if row["c"]<2:
            c=row['c'];g=(2-c)/12;v=row["V_for_positive_finite_gap_over_delta"]
            assert upper(v,c/v,g)<c/v
    return cases

def lower_tapes():
    reports=[]
    for m,a in ((4,.4),(6,.75),(7,.975),(10,1.)):
        d=a/m
        n=10000;den=0;zcount=0;bayes=0;events=0
        for _ in range(n):
            ordinary=[rng.expovariate(1/m) for _ in range(m)]
            add=[rng.expovariate(d) for _ in range(m)]
            j,l=sorted(range(m),key=ordinary.__getitem__)[:2]
            t,u=ordinary[j],ordinary[l];y=1-t/u
            b=sum(x<t for x in add);bb=sum(x<u for x in add)
            if b and y>=a:zcount+=1
            counts=Counter()
            for donor in range(m):
                times=ordinary.copy()
                times[donor]=times[donor]/(1-a) if a<1 else float("inf")
                win=min(range(m),key=times.__getitem__)
                for receiver in range(m):
                    counts[win if times[win]<add[receiver] else m+receiver]+=1
                    den+=1
            miss=m*m-sum(sorted(counts.values(),reverse=True)[:2])
            bayes+=miss
            if b<=m-2:
                floor=m*max(b-1,0)+(m-bb if b and y<a else 0)
                assert miss>=floor;events+=1
        expected=a*(1-a)**2/((1-a/m)*(1-a/m+a*(1-a)))
        z=abs(zcount-n*expected)/(1+n*expected*(1-expected))**.5
        assert z<5
        reports.append(dict(m=m,a=a,tapes=n,direct_choices=den,pointwise=events,miss_count=bayes,empirical_ratio=bayes/(den*d),lost_event_z=z))
    return reports

def law(v):
    x=[0 if rng.random()<.58 else rng.expovariate(1) for i in range(v)]
    if not sum(x):x[rng.randrange(v)]=1
    return [t/sum(x) for t in x]

def switch_tapes():
    cnt=Counter();u1=u2=y1=y2=0.
    for trial in range(180000):
        v=rng.randrange(4,17)
        g=rng.choice((.02,.04,.08,.12))
        d=(2-12*g)/v
        q=law(v)
        e=[rng.expovariate(1) for i in range(v)]
        extra=rng.expovariate(1)
        pair,i,pr=proposal(q,e,d,g,extra)
        order=sorted([r for r in range(v) if q[r]],key=lambda r:e[r]/q[r])
        j=order[0]
        assert pair[0]==j and pair[1]!=j
        if len(order)>1:assert pair[1]==order[1]
        t=e[j]/q[j]
        s=[(e[r]/q[r],r) for r in order[1:]]
        s.append((t+extra/q[j],j))
        u,l=min(s);z=u-t;y=z/u
        cnt["tapes"]+=1
        if l==j:cnt["dummy"]+=1
        u1+=u;u2+=u*u;y1+=y;y2+=y*y
        low=[r for r in range(v) if q[r]<=g*d];m=len(low)
        mode="A" if m*d<=1-4*g else "B"
        if mode=="B":
            pos=sum(max(0,(1-2*g)*a-d) for a in q)
            assert pos>=4*g-1e-10
            W=sum(a/2*((1-d/a-g)**2-g*g) for a in q if a and d/a<1-2*g)
            assert W>=8*g*g-1e-10
        want=0.;which=None
        if 1<=u<=2 and g<y<1-g and (mode=="A" or d/q[j]+g<y):
            for r in low:
                if r in (j,l):continue
                if e[r]>=q[r]*t+d*t:continue
                if any(e[a]-q[a]*t < q[a]*z+d*t for a in low if a not in (r,j,l)):continue
                assert which is None
                which=r
                want=.5*math.exp(m*d*t-4)*(g/(1-y) if mode=="A" else 1)
        assert which==i and abs(want-pr)<1e-10 and 0<=pr<=.5
        if i is not None:
            cnt["candidate_"+mode]+=1
            # Reconstruct a real late winner under an additional mass transfer.
            p=q.copy();dest=rng.randrange(v)
            move=min(d,p[j]);p[j]-=move;p[dest]+=move
            win=min((r for r in range(v) if p[r]),key=lambda r:e[r]/p[r])
            if len(order)>1 and order[1]==win and p[win]<=(1+g/2)*q[win]:
                assert mode=="A"
                assert y<=move/q[j]+g*(1-y)/2+1e-12
                cnt["moderate_late_loss_case"]+=1
    n=cnt["tapes"]
    means=[z/n for z in (u1,u2,y1,y2)]
    for found,expected,tol in zip(means,(2,6,.5,1/3),(.025,.15,.005,.005)):
        assert abs(found-expected)<tol
    return dict(counts=cnt,simulation_moments=means)

def thresholds():
    # Moment identities for the uniform gap and both kernel profiles.
    exact=0
    for g in (F(1,100),F(1,16),F(1,8)):
        for mask in range(1,100):
            frac=F(mask,100)
            span=max(F(0),min(1-g,(frac+g/2)/(1+g/2))-g)
            assert span<=frac
            if g+frac<1-g:
                integral=((1-g-frac)**2-g*g)/2
                assert integral>=(1-2*g-frac)**2/2
            exact+=1
    return exact

if __name__=="__main__":
    report={}
    for fn in (finite,thresholds,lower_tapes,switch_tapes):
        report[fn.__name__]=fn()
        print(fn.__name__,report[fn.__name__])
    Path("phase_exp_check.json").write_text(json.dumps(report,indent=2))
