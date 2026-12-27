"""Pathwise margin guarantee on any output tape. No future target tokens enter a plan."""
import math,heapq
from guard.seeded import source,as_tree

UNIT=1_000_000
TOLL=650000
CAP=4*UNIT
def prices(hist,words,g):
    q,_=source(hist,words)
    if not q:q={198:1.} # A newline in Qwen.
    z=[(math.log(p)+float(g[a]),a) for a,p in q.items()]
    lead=max(t for t,a in z)
    return {a:TOLL+min(CAP,math.ceil(UNIT*(lead-t))) for t,a in z}
def best(hist,words,noise,b=4):
    assert 0<=b<=4 and len(noise)>=b+1
    todo=[];used=[]
    def expand(v,prefix):
        for a,t in prices(hist,words+list(prefix),noise[len(prefix)]).items():
            heapq.heappush(todo,(v+t,prefix+(a,)))
    expand(0,())
    while len(used)<b:
        v,x=heapq.heappop(todo)
        used.append(x)
        expand(v,x)
    assert todo[0][0]<TOLL+CAP
    return as_tree(used),todo[0][0]
def enumerate_limit(hist,words,noise,b=4):
    # Independent depth-first search. No bound depends on actual future target words.
    limit=(b+1)*TOLL
    paths=[]
    def visit(path,c):
        if c+TOLL>limit:return
        q,_=source(hist,words+list(path))
        if not q:q={198:1.}
        z={a:math.log(v)+float(noise[len(path),a]) for a,v in q.items()}
        winner=max(z.values())
        for a,s in z.items():
            value=c+TOLL+min(CAP,math.ceil((winner-s)*UNIT))
            if value<=limit:
                p=path+(a,)
                paths.append((value,p))
                visit(p,value)
    visit((),0)
    paths.sort()
    assert len(paths)>b and paths[b][0]<=limit<TOLL+CAP
    return as_tree([p for v,p in paths[:b]]),paths[b][0]
def certificate(hist,p,answer,noise,ends):
    # Outside the decision and timing code. Recompute the entire schedule from scratch.
    want=set(ends)
    assert len(want)==len(ends) and max(want)==len(answer)
    spent=[];starts=[];radii=[];predict=[];missed=0
    policy={}
    for i,y in enumerate(answer):
        if not i or i in want:
            starts.append(i)
            policy,rho=enumerate_limit(hist,p+answer[:i],noise[i:])
            radii.append(rho)
        costs=prices(hist,p+answer[:i],noise[i])
        spent.append(costs.get(y,CAP+TOLL))
        missed+=y not in costs
        if y not in policy or i+1==len(answer):
            predict.append(i+1)
            if i+1<len(answer):assert sum(spent[starts[-1]:])>=radii[-1]
        policy=policy.get(y,{})
    assert predict==list(ends)
    bound=min(radii)
    cost=calls=paid=0;gap=10**14
    steps=iter(zip(ends,radii));end,rho=next(steps)
    for i,x in enumerate(spent):
        if i==end:
            calls+=1;paid+=rho
            end,rho=next(steps)
        assert cost>=paid and cost>=bound*calls
        if calls:gap=min(gap,cost-paid)
        cost+=x
    return dict(n=len(answer),calls=len(ends),radii=radii,prices=spent,unlisted=missed,
                worst=int(bound),paid=int(sum(radii[:-1])),sum_before_last=int(sum(spent[:-1])),
                upper=int(min(len(answer),1+sum(spent[:-1])//bound)),prefix_gap=None if not calls else int(gap))
