"""Pathwise-safe greedy spelling. Scalar reference usable without Torch or model weights.

A path is a list of (probability_of_proposed_token, strongest_probability, unique_winner).
The proposal and all these scores must be computed from the prefix and proposed word
alone. Stop using a plan after any mismatch with the proposal.
"""
import math

HALF=math.log(2.)
EPS=1.e-7

def rank_cost(x,m,already):
    if already:return 0.
    # Strictly more than the infimum, never more than the universal half-mixture.
    return min(HALF,math.log1p(max(0.,m-x))+EPS)

def future_cost(x,future):
    return math.log1p(x*math.expm1(max(0.,future)))

def backward(path,delta):
    """Minimum starting credit under our numerical rank convention, before each action."""
    B=[0.]*(len(path)+1)
    for i in reversed(range(len(path))):
        x,m,already=path[i]
        assert 0.<x<=m<=1.+1.e-12
        B[i]=max(rank_cost(x,m,already),future_cost(x,B[i+1]-delta))
    return B

def reward(x,c):
    """Log likelihood ratio on the prescribed outcome, including c=0 and large costs."""
    return math.log1p(-math.expm1(-c)*(1.-x)/x)

def necessary_spend(x,A,goal):
    """Minimum present log loss charged on a different word to preserve next-step capacity."""
    if A>=goal:return 0.
    if A+reward(x,A)<goal-1.e-10:return math.inf
    if x>=1.:return math.inf
    mass=x*math.expm1(goal-A)/(1.-x)
    if mass>=1.:return math.inf
    return -math.log1p(-mass)

def schedule(path,A,delta,policy='lookahead',B=None):
    """Return log-costs, or None to abstain. A is the balance after this step's delta."""
    if B is None:B=backward(path,delta)
    if A<B[0]-1.e-11:return None
    costs=[]
    for i,(x,m,already) in enumerate(path):
        c=rank_cost(x,m,already)
        if policy=='full':c=A
        elif policy=='half':c=min(HALF,A)
        elif policy=='guarantee':
            request=necessary_spend(x,A,HALF-delta)
            c=max(c,min(A,request))
        elif policy=='lookahead':
            request=necessary_spend(x,A,B[i+1]-delta)
            c=max(c,request)
        elif policy!='greedy':raise ValueError(policy)
        if c>A+1.e-9:return None
        c=max(0.,min(A,c))
        if not already:assert c>math.log1p(max(0.,m-x))-1.e-12
        costs.append(c)
        A+=reward(x,c)+delta
    return costs

def score(path,costs,matched):
    """Additional NLL for actual tokens only. -1 ends the available reference chain."""
    if costs is None:return 0.,0.,0.
    loss=0.;peak=0.;shock=0.
    for (x,m,old),c,hit in zip(path,costs,matched):
        if hit<0:break
        diff=-reward(x,c) if hit else c
        loss+=diff
        peak=max(peak,loss)
        shock=max(shock,diff)
        if not hit:break
    return loss,peak,shock

def checks():
    import random
    rnd=random.Random(92031)
    n=0
    event=0
    for _ in range(5000):
        path=[]
        for i in range(rnd.randint(1,12)):
            probs=[rnd.expovariate(1.) for _ in range(rnd.randint(2,27))]
            z=sum(probs)
            x=probs[0]/z;m=max(probs)/z
            path.append((x,m,x==m))
        d=rnd.choice((.003,.01,.0))
        B=backward(path,d)
        assert max(B)<=HALF+1.e-12
        event+=int(B[0]>rank_cost(*path[0])+1.e-9)
        for A in (B[0],max(0.,B[0]-1.e-5),HALF,30.):
            for policy in ('full','half','guarantee','lookahead'):
                costs=schedule(path,A,d,policy,B)
                assert (costs is not None)==(A>=B[0]-1.e-11)
                if costs is None:continue
                q=A
                for i,((x,m,old),c) in enumerate(zip(path,costs)):
                    p=math.exp(-c)
                    assert old or x*p+(1-p)>p*m
                    assert q>=c-1.e-10
                    q+=reward(x,c)+d
                    assert q>B[i+1]-1.e-9
                for first_error in range(len(path)+1):
                    a=[1]*first_error+[0]*(len(path)-first_error)
                    loss,_,_=score(path,costs,a)
                    assert loss<=A+first_error*d+1.e-9
                    n+=1
        # Find the threshold independently by maximizing every correct-token probability
        # until the first rank constraint is infeasible.
        def feasible(a):
            for x,m,old in path:
                if a<rank_cost(x,m,old):return False
                a+=reward(x,a)+d
            return True
        lo,hi=0.,HALF
        for _ in range(36):
            mid=(lo+hi)/2
            if feasible(mid):hi=mid
            else:lo=mid
        assert abs(hi-B[0])<2.e-10
    print('5000 randomized paths,',n,'possible error locations,',event,'suffix constraints active')
if __name__=='__main__':checks()
