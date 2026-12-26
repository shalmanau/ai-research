"""Reference controller for arbitrary finite draft trees. No numerical packages.

A node is a dictionary from proposed next token to the subtree below that token.
{} is a leaf: verify the normal bonus token.  The reference drafts are made
at the reference decoder's round boundaries, never at the challenger's by fiat.
The application supplies the *committed* tokens, including the mismatching or
bonus token.  It must never pass rejected guesses to commit().
"""
from dataclasses import dataclass
from typing import Callable,Iterable,Sequence
from itertools import chain
Tree=dict[int,dict]
def spine(xs:Iterable[int])->Tree:
    tree={}
    for x in reversed(tuple(xs)):tree={x:tree}
    return tree
def unspine(t:Tree)->tuple[int,...]:
    out=[]
    while t:
        if len(t)!=1:raise ValueError('not a single path')
        w,t=next(iter(t.items()))
        out.append(w)
    return tuple(out)
def paths(t:Tree,prefix=()):
    for w,u in t.items():
        path=prefix+(w,)
        yield path
        yield from paths(u,path)
def build(nodes)->Tree:
    out={}
    for path in nodes:
        g=out
        for w in path:g=g.setdefault(w,{})
    return out
def covers(t:Tree,required:Tree)->bool:
    return all(w in t and covers(t[w],b) for w,b in required.items())
def needed(t:Tree,left:int,eos=())->Tree:
    """The last token is always delivered as bonus or correction, even if not proposed."""
    if left<=1:return {}
    return {w:needed(b,left-1,eos) for w,b in t.items() if w not in eos}
def size(t:Tree)->int:
    return len(t)+sum(size(s) for s in t.values())
def bounded(seq,limit):
    out=[]
    for p in seq:
        if p not in out:
            if len(out)==limit:break
            out.append(p)
    t=build(out)
    if size(t)>limit:raise ValueError('non-prefix-closed priority list')
    return t
def protect(proposal,required,capacity):
    """Retain the complete residual before spending optional slots on new nodes."""
    if size(required)>capacity:raise ValueError('reference does not fit')
    if size(proposal)<=capacity and covers(proposal,required):return proposal
    return bounded(chain(paths(required),paths(proposal)),capacity)
def verify(tree:Tree,continuation:Sequence[int],eos=())->tuple[int,...]:
    """The only function reading the future. Simulate a single exact greedy verification."""
    words=[]
    for word in continuation:
        words.append(word)
        if word in eos or word not in tree:break
        tree=tree[word]
    return tuple(words)
@dataclass(frozen=True)
class Step:
    start:int
    end:int
    charge:int
    paid_back:int
    before:int
    after:int
    forced:bool
    mandatory:int
    nodes:int

class Guard:
    def __init__(self,base:Callable,capacity:int,limit:int,*,initial=1,cap=1,eos=()):
        """base(confirmed_prefix) returns a fresh tree. Prompt, if any, belongs to base.
        limit is maximum output length, fixed before seeing the target stream.
        cap=None retains all savings. 0<=initial<=cap otherwise.
        """
        if not (isinstance(initial,int) and initial>=0 and capacity>=0 and limit>=1 and
                (cap is None or (isinstance(cap,int) and cap>=initial))):raise ValueError('budget')
        self.base=base;self.width=capacity;self.limit=limit;self.cap=cap;self.eos=frozenset(eos)
        self.initial=initial;self.credit=initial
        self.completed=0;self.verified=0;self.y=[];self.tail=None;self.opened=False
        self.pending=None;self.closed=False;self.ref_ends=[];self.steps=[]
    def _open(self):
        if self.tail is None:
            self.tail=self.base(tuple(self.y))
            if size(self.tail)>self.width:raise ValueError('oversized reference tree')
            self.opened=True
    def plan(self,proposal:Tree):
        if self.pending is not None or self.closed:raise RuntimeError('invalid plan order')
        if size(proposal)>self.width:raise ValueError('oversized proposal')
        left=self.limit-len(self.y)
        if self.credit==0:
            self._open();mandatory=needed(self.tail,left,self.eos)
        else:mandatory={}
        selected=protect(proposal,mandatory,self.width)
        self.pending=(selected,size(mandatory),selected!=proposal)
        return selected
    def commit(self,words:Sequence[int],*,stop=False):
        if self.pending is None or self.closed or len(words)<1:raise RuntimeError('invalid commit')
        if len(self.y)+len(words)>self.limit:raise ValueError('max tokens')
        selected,m,forced=self.pending
        node=selected
        for i,w in enumerate(words):
            term=(w in self.eos or len(self.y)+i+1==self.limit or (stop and i+1==len(words)))
            if (i==len(words)-1)!=(term or w not in node):
                raise ValueError('did not commit exactly the accepted prefix and one more token')
            if w in node:node=node[w]
        start=len(self.y);before=self.credit;old=self.completed
        for i,w in enumerate(words):
            self._open()
            self.y.append(w)
            self.closed=(w in self.eos or len(self.y)==self.limit or (stop and i+1==len(words)))
            if self.closed or w not in self.tail:
                self.completed+=1;self.ref_ends.append(len(self.y))
                self.tail=None;self.opened=False
            else:self.tail=self.tail[w]
        delta=self.completed-old
        self.credit=before+delta-1
        if self.cap is not None:self.credit=min(self.cap,self.credit)
        self.verified+=1
        if self.credit<0 or self.verified>self.completed+self.initial:raise AssertionError('contract')
        self.steps.append(Step(start,len(self.y),1,delta,before,self.credit,forced,m,size(selected)))
        self.pending=None
    def run(self,target:Sequence[int],challenge:Callable):
        if len(target)<1 or len(target)>self.limit:raise ValueError('target')
        while not self.closed:
            t=len(self.y)
            v=self.plan(challenge(tuple(self.y)))
            tokens=verify(v,target[t:],self.eos)
            self.commit(tokens,stop=(t+len(tokens)==len(target)))
        return self.steps
def independent(target,base,eos=()):
    """Ordinary decoding oracle used only to compare against online virtual boundaries."""
    i=0;ends=[]
    while i<len(target):
        block=verify(base(tuple(target[:i])),target[i:],eos)
        i+=len(block);ends.append(i)
        if block[-1] in eos:break
    return ends
