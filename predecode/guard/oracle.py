"""An online verifier tree matching the ex-post shortest schedule of switchable, truncatable proposals.

Depth is preserved. Node count need not be. No target tokens enter plan() before commitment.
"""
from guard.certificate import verify,needed,build,paths,size
from itertools import chain
def join(*trees):
    """Persistent union. Inputs must be treated as immutable."""
    out={}
    for t in trees:
        for x,s in t.items():
            if x not in out:out[x]=s
            else:out[x]=join(out[x],s)
    return out
def depth(tree):
    return max((depth(q)+1 for q in tree.values()),default=0)
def bound(total_nodes,max_depth):
    """Sum over surviving suffix lengths. The reference may be any tree."""
    d=min(total_nodes,max_depth)
    return d*total_nodes-d*(d-1)//2

class Closure:
    def __init__(self,sources,limit,*,eos=()):
        """sources is a sequence of pure functions of the *verified* output prefix only."""
        self.sources=tuple(sources)
        if not self.sources or limit<=0:raise ValueError('supply at least one source and a positive limit')
        self.eos=frozenset(eos);self.limit=limit
        self.tokens=[];self.ends=[];self.nodes=[];self.depths=[];self.fresh=[];self.closed=False
        self.pending=None
        self._refresh({})
    def _refresh(self,carry):
        fresh=join(*(q(tuple(self.tokens)) for q in self.sources))
        self.current=join(carry,fresh)
        self.new=fresh
    def plan(self):
        if self.pending is not None or self.closed:raise RuntimeError('invalid plan order')
        remaining=self.limit-len(self.tokens)
        self.pending=needed(self.current,remaining,self.eos)
        self.nodes.append(size(self.pending));self.depths.append(depth(self.pending))
        self.fresh.append(size(needed(self.new,remaining,self.eos)))
        return self.pending
    def commit(self,words,*,stop=False):
        if self.pending is None or self.closed or not len(words):raise RuntimeError('invalid commit')
        if len(words)+len(self.tokens)>self.limit:raise ValueError('too long')
        p=self.pending
        for i,w in enumerate(words):
            term=(w in self.eos or len(self.tokens)+i+1==self.limit or (stop and i+1==len(words)))
            if (i==len(words)-1)!=(term or w not in p):raise ValueError('bad verification length')
            if w in p:p=p[w]
        for i,w in enumerate(words):
            self.tokens.append(w)
            self.closed=w in self.eos or len(self.tokens)==self.limit or (stop and i+1==len(words))
            if not self.closed:self._refresh(self.current.get(w,{}))
        self.pending=None
        self.ends.append(len(self.tokens))
    def run(self,y):
        if not 1<=len(y)<=self.limit:raise ValueError('bad length')
        while not self.closed:
            t=len(self.tokens)
            words=verify(self.plan(),y[t:],self.eos)
            self.commit(words,stop=t+len(words)==len(y))
        return self

def clairvoyant(y,sources,*,eos=(),truncate=True):
    """Independent, future-informed shortest path. No union construction or residuals.

    If truncate=False, answer[i] uses the fewest rounds to reach or pass prefix i.
    If True, any path can be cut at an arbitrary depth in each verification.
    """
    sources=tuple(sources)
    n=next((i+1 for i,w in enumerate(y) if w in eos),len(y))
    d=[0]+[n+1]*n
    for i in range(n):
        if d[i]>n:continue
        for predict in sources:
            tree=predict(tuple(y[:i]))
            j=i
            while j<n:
                w=y[j];j+=1
                if truncate:d[j]=min(d[j],d[i]+1)
                if w not in tree or w in eos:break
                tree=tree[w]
            d[j]=min(d[j],d[i]+1)
    for i in range(n-1,0,-1):d[i]=min(d[i],d[i+1])
    return d[1:]
def timeline(ends):
    return [j for j,(s,e) in enumerate(zip([0]+ends,ends),1) for i in range(s,e)]
