"""Independent finite checks for the mass identities. No network or model files."""
from fractions import Fraction as F
import math,random,decimal
from itertools import product,combinations
from intsafe.normalization import exp_up,UNIT
def z(A,S):
    return sum(A[i][i]/sum(A[i][j] for j in S) for i in S)
def exact():
    val=[F(1,4),F(1,2),F(1),F(2),F(4)]
    cases=0
    for a,b,c in product(val,repeat=3):
        q=1-1/(1+a+1/c)-1/(1+b+1/a)-1/(1+c+1/b)
        assert q==(a*b*c-1)**2/((1+c+a*c)*(1+a+a*b)*(1+b+b*c))
        assert (q==0)==(a*b*c==1)
    for a,b,c,d,e,f in product(val,repeat=6):
        A=[[F(1),a,b],[c,F(1),d],[e,f,F(1)]]
        good=all(z(A,S)==1 for S in [(0,1),(1,2),(0,2),(0,1,2)])
        assert good==all(x==A[0][j]*row[0] for row in A for j,x in enumerate(row))
        cases+=1
    print('rational triple identities',len(val)**3,'positive matrices',cases)
    for v in range(3,51):
        A=[[F(1)]*v for _ in range(v)]
        A[1][2]=F(2);A[2][1]=F(1,2)
        assert z(A,range(v))<1 and all(z(A,pair)==1 for pair in combinations(range(v),2))
        A[1][0]=F(v,2*(v-1))
        assert z(A,range(v))==1 and [p for p in combinations(range(v),2) if z(A,p)!=1]==[(0,1)]
    print('necessity of separate tests checked for V=3..50')
def stochastic():
    rng=random.Random(77890);high=0;worst=0
    for k in range(3000):
        v=rng.randint(2,12)
        A=[[math.exp(rng.uniform(-7,7)) for j in range(v)] for i in range(v)]
        K=[[x/sum(row) for x in row] for row in A]
        h=[row[i] for i,row in enumerate(K)]
        total=sum(h);mu=[q/total for q in h]
        kl=sum(mu[i]*mu[j]*math.log(mu[j]/K[i][j]) for i,j in product(range(v),repeat=2))
        Q=[(i,j,math.log(K[i][j]*K[j][i]/(h[i]*h[j]))) for i,j in product(range(v),repeat=2)]
        rep=-math.log(total)-.5*sum(mu[i]*mu[j]*y for i,j,y in Q)
        high=max(high,abs(kl-rep))
        tv2=sum(mu[i]*((sum(abs(a-b) for a,b in zip(row,mu))*.5)**2) for i,row in enumerate(K))
        worst=max(worst,tv2-kl*.5)
        assert abs(kl-rep)<1e-10 and tv2<=.5*kl+1e-12
    print('KL identity and TV bound',k+1,'max discrepancy',high,'worst violation',worst)
def limits():
    D=decimal.Decimal
    with decimal.localcontext() as c:
        c.prec=55
        for i in range(-400000,400001,79):
            assert D(exp_up(i))/UNIT>=(D(i)/4096).exp()
        assert exp_up(0)==UNIT
    print('integer majorant',len(range(-400000,400001,79))+1)
    cases=0
    for n in range(1,6):
        for f in product(range(n),repeat=n):
            x=list(range(n));numbers={}
            for m in range(1,n+1):
                x=[f[j] for j in x]
                returning=sum(i==j for i,j in enumerate(x))
                rest=returning-sum(t*q for t,q in numbers.items() if m%t==0)
                assert rest>=0 and rest%m==0
                numbers[m]=rest//m
            for m in range(n+1,2*n+2):
                x=[f[j] for j in x]
                assert sum(i==j for i,j in enumerate(x))==sum(t*q for t,q in numbers.items() if m%t==0)
            cases+=1
    print('finite maps checked at powers through 2V+1',cases)
if __name__=='__main__':exact();stochastic();limits()
