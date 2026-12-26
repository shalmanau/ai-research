"""Protect independent reference decoders simultaneously, including asynchronous round boundaries."""
from guard.certificate import Guard,needed,paths,build,protect,size,verify,bounded
from itertools import chain
class InsufficientWidth(ValueError):
    def __init__(self,width,minimum):
        super().__init__(f'This prefix needs at least {minimum} nodes, got {width}.')
        self.width=width;self.minimum=minimum

class Portfolio:
    def __init__(self,bases,capacity,limit,*,allowances=None,caps=None,eos=()):
        bases=tuple(bases)
        if not bases:raise ValueError('empty reference set')
        allowances=list(allowances if allowances is not None else [0]*len(bases))
        caps=list(caps if caps is not None else [None]*len(bases))
        if len(allowances)!=len(bases) or len(caps)!=len(bases):raise ValueError('one budget per reference')
        self.refs=[Guard(b,capacity,limit,initial=k,cap=c,eos=eos) for b,k,c in zip(bases,allowances,caps)]
        self.width=capacity;self.limit=limit;self.eos=frozenset(eos);self.mandatory=[]
    @property
    def tokens(self):return self.refs[0].y
    @property
    def rounds(self):return self.refs[0].verified
    @property
    def closed(self):return self.refs[0].closed
    def constraints(self):
        if self.closed or self.refs[0].pending is not None:raise RuntimeError('invalid plan order')
        left=self.limit-len(self.tokens)
        rules=[]
        for r in self.refs:
            if r.credit==0:
                r._open()
                mandatory=needed(r.tail,left,self.eos)
                rules.append(mandatory)
        return build(chain.from_iterable(paths(x) for x in rules))
    def plan(self,proposal=None,*,priorities=()):
        core=self.constraints()
        m=size(core)
        if m>self.width:raise InsufficientWidth(self.width,m)
        if proposal is not None:
            selected=protect(proposal,core,self.width)
        else:
            # priorities is a possibly lazy, prefix-closed sequence of complete paths.
            selected=bounded(chain(paths(core),priorities),self.width)
        for g in self.refs:
            if g.plan(selected)!=selected:raise AssertionError('uncovered obligation')
        self.mandatory.append(m)
        return selected
    def commit(self,words,*,stop=False):
        for g in self.refs:g.commit(words,stop=stop)
    def run(self,target,challenger):
        if not 1<=len(target)<=self.limit:raise ValueError('invalid output length')
        while not self.closed:
            t=len(self.tokens)
            tree=self.plan(challenger(tuple(self.tokens)))
            words=verify(tree,target[t:],self.eos)
            self.commit(words,stop=t+len(words)==len(target))
        return self
