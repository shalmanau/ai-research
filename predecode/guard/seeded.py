"""Causal stochastic proposals. No target distribution or learned model is used."""
import numpy as np
from pathlib import Path
from functools import lru_cache
import heapq,math,collections,struct,subprocess
from guard.race_bound import mask,F
from guard.online import key
STATIC={k:tuple(w for w,_ in mask(k,F(1,3),depth=8)) for k in (2,4,8)}
MODES=('single','copy','plain_chain','shared_chain','fixed4','fixed8','plain4','shared4','shared8','trim','plain_trim','blend4','margin4')
class Table:
    def __init__(self,path):
        raw=Path(path).read_bytes()
        self.raw=raw
        n=pos=entries=last=0
        self.index={}
        while pos<len(raw):
            k,total,h=struct.unpack_from('<QII',raw,pos)
            assert k>last and 0<h<=16 and total>=2
            n+=1;entries+=h
            self.index[k]=pos+8
            pos+=16+h*8
            last=k
        assert pos==len(raw)
        self.count=entries
    @lru_cache(maxsize=131072)
    def lookup(self,k):
        p=self.index.get(k)
        if p is None:return None
        total,h=struct.unpack_from('<II',self.raw,p)
        values=struct.unpack_from('<'+'II'*h,self.raw,p+8)
        return total,tuple(zip(values[::2],values[1::2]))
def static_read(hist,words):
    k=key(words)
    for n in (3,2,1):
        if len(words)<n:continue
        row=hist.lookup(k&((1<<(18*n))-1))
        if row:return n,row[0],row[1]
    return 0,0,()
def matches(words,maxlen=64):
    last=words[-1]
    for j in range(len(words)-2,-1,-1):
        if words[j]!=last:continue
        d=1
        while d<maxlen and j>=d and words[-1-d]==words[j-d]:d+=1
        yield d,j
def source(hist,words):
    # A finite context model on a fixed corpus and an online suffix cache.
    n,total,items=static_read(hist,words)
    pairs=list(matches(words))
    if not items and not pairs:return {},.0
    base={t:float(c) for t,c in items}
    stored=sum(base.values());cover=stored/max(1,total)
    base_cert=(.44+.13*n)*(.63+.37*total/(total+6))*cover**.38
    prob={v:q/stored for v,q in base.items()}
    if not pairs:return prob,base_cert
    d=max(z[0] for z in pairs)
    seen=collections.defaultdict(float)
    for a,j in pairs:
        if a>=d-1:seen[words[j+1]]+=.18**(d-a)/(1+.002*(len(words)-1-j))
    raw=sum(seen.values())
    mix=(.11,.42,.71,.85,.928,.97,.99)[min(7,d)-1]
    if not items:mix=1.
    elif d<=n:mix*=1-.52*max(base.values())/stored
    cert=(.36,.63,.79,.875,.932,.967,.988)[min(7,d)-1]
    q={k:(1-mix)*v for k,v in prob.items()}
    for sym,p in seen.items():q[sym]=q.get(sym,0.)+mix*p/raw
    return q,(1-mix)*base_cert+mix*cert
def longest(words,limit=4):
    best=max(matches(words),default=None)
    if not best:return []
    start=best[1]+1
    return words[start:start+limit]
def as_tree(lines):
    t={}
    for path in lines:
        p=t
        for a in path:p=p.setdefault(a,{})
    return t
def order(hist,words,g,aware):
    probs,coverage=source(hist,words)
    if not probs:return []
    scores=[]
    for a,p in probs.items():
        scores.append((math.log(p)+(float(g[a]) if aware else 0.),a))
    scores.sort(key=lambda t:(-t[0],t[1]))
    m=scores[0][0]
    # A Gumbel logit error model with scale 0.80. Missing support mass
    # affects the decision to continue a branch as well as which arm to open.
    scaled=[(math.exp((z-m)*1.25),a) for z,a in scores]
    weight=coverage/sum(x for x,_ in scaled)
    if aware=='blend':
        return sorted([(.75*v*weight+.25*coverage*probs[a],a) for v,a in scaled],key=lambda t:(-t[0],t[1]))
    return [(v*weight,a) for v,a in scaled]
def tree(hist,words,noise,budget,aware,cut=0.,depth=8,deny=()):
    if budget<=0 or depth<=0:return {}
    todo=[];used=[]
    def visit(path,w):
        k=len(path)
        if k>=depth:return
        childs=order(hist,words+list(path),noise[k],aware)
        for i,(p,a) in enumerate(childs):
            if i>=budget or w*p<cut:break
            if a in deny:continue
            u=path+(a,);heapq.heappush(todo,(-w*p,k+1,u))
    visit((),1.)
    while todo and len(used)<budget:
        v,k,path=heapq.heappop(todo);used.append(path)
        if len(used)<budget:visit(path,-v)
    return as_tree(used)
def preset(hist,words,noise,paths,aware=True):
    done={():()};prev={}
    for rank in paths:
        prefix=rank[:-1];k=len(prefix)
        if prefix not in done or k>=len(noise):continue
        if prefix not in prev:
            prev[prefix]=order(hist,words+list(done[prefix]),noise[k],aware)
        if len(prev[prefix])>=rank[-1]:done[rank]=done[prefix]+(prev[prefix][rank[-1]-1][1],)
    return as_tree(done.values())
def useful(t,left,eos):
    if left<=1:return {}
    return {a:useful(v,left-1,eos) for a,v in t.items() if a not in eos}
def plan(method,hist,words,noise,left,eos):
    if left<=1 or method=='single':return {}
    z=noise[:min(left-1,8)]
    if method=='margin4':
        from guard.price import best
        t,_=best(hist,words,noise)
    elif method=='blend4':
        t=tree(hist,words,z,4,'blend',depth=len(z))
    elif method=='copy':t=as_tree([longest(words,4)])
    elif method=='plain_chain' or method=='shared_chain':
        t=preset(hist,words,z,[(1,)*i for i in range(1,5)],method=='shared_chain')
    elif method.startswith('fixed'):t=preset(hist,words,z,STATIC[int(method[-1])])
    elif method in ('trim','plain_trim'):
        t=tree(hist,words,z,4,method=='trim',cut=.119,depth=len(z))
    elif method in ('plain4','shared4','shared8'):
        t=tree(hist,words,z,int(method[-1]),method!='plain4',depth=len(z))
    else:raise KeyError(method)
    return useful(t,left,eos)
