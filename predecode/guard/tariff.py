"""Worst-case tariff for ending a single outstanding reference verification.

A tree is {predicted_token: subtree}. {} still owes one bonus/correction token.
All amounts are nonnegative integers. Price index is the number of draft nodes.
No probabilities, target logits or future tokens are required.
"""
from __future__ import annotations
from dataclasses import dataclass
from operator import index
from guard.certificate import size,needed,verify,paths,build,covers

def price(spec):
    a=tuple(map(index,spec))
    if not a or a[0]<=0 or sorted(a)!=list(a):raise ValueError("need a positive nondecreasing integer tariff")
    return a
def affine(width,a,b):
    if width<0 or a<0 or b<0:raise ValueError("invalid width or unit cost")
    return price(a+b*(n+1) for n in range(width+1))
@dataclass(frozen=True)
class Plan:
    children:dict[int,Plan]
    cost:int
    first:dict
    values:frozenset[int]
    # The smallest prefix-closed tree which leaves no missed child more costly than threshold.
    def require(self,threshold):
        return {k:x.require(threshold) for k,x in self.children.items() if x.cost>threshold}
    def unpaid(self,tree):
        return max((child.unpaid(tree[k]) if k in tree else child.cost
                    for k,child in self.children.items()),default=0)

def compile_tree(tree,spec):
    """Dynamic program, does not enumerate subtrees. 'tree' must already exclude terminal edges."""
    fees=price(spec)
    if size(tree)>=len(fees):raise ValueError('oversize')
    def calculate(t):
        children={w:calculate(u) for w,u in t.items()}
        thresholds={0}
        for c in children.values():thresholds.update(c.values)
        best=None
        for threshold in sorted(thresholds):
            first={w:c.require(threshold) for w,c in children.items() if c.cost>threshold}
            # For a tie, prefer a larger first tree, avoiding unnecessary rounds.
            n=size(first);item=(fees[n]+threshold,-n)
            if best is None or item<best:
                best=item;keep=first
        value=best[0]
        thresholds.add(value)
        return Plan(children,value,keep,frozenset(thresholds))
    out=calculate(tree)
    assert out.cost==fees[size(out.first)]+out.unpaid(out.first)
    return out

def chain_quote(residual,proposal,fees):
    """Closed-form decision for a chain and subadditive fee per number of *positions*."""
    for i,w in enumerate(residual):
        if i>=len(proposal) or proposal[i]!=w:
            return fees[len(proposal)]+fees[len(residual)-i-1]
    return fees[len(proposal)]
class TariffGuard:
    """One exact verification at a time, paid for on the first issued token.

    The control is over tariff units, not elapsed time. The baseline routine is pure,
    or supplied by the user with state advanced only at its own boundaries.
    """
    def __init__(self,base,fees,limit,extra=0,eos=()):
        if index(limit)<1 or index(extra)<0:raise ValueError('budget')
        self.base=base;self.fees=price(fees);self.limit=limit;self.extra=extra;self.eos=frozenset(eos)
        self.tokens=[];self.ref_bill=0;self.our_bill=0;self.ref_rounds=0;self.rounds=0
        self.pending=None;self.tail=None;self.closed=False;self.peak=0;self.ref_at=[];self.our_at=[]
    def _open(self):
        if self.tail is None:
            self.tail=self.base(tuple(self.tokens))
            q=size(self.tail)
            if q>=len(self.fees):raise ValueError('reference overflow')
            self.ref_bill+=self.fees[q]
            self.ref_rounds+=1
    @property
    def balance(self):return self.extra+self.ref_bill-self.our_bill
    def plan(self,proposal=None):
        """Pass None to minimize worst-case payment for the current outstanding round."""
        if self.closed or self.pending is not None:raise RuntimeError('invalid plan order')
        self._open()
        remaining=needed(self.tail,self.limit-len(self.tokens),self.eos)
        opt=compile_tree(remaining,self.fees)
        assert opt.cost<=self.balance
        if proposal is not None and size(proposal)>=len(self.fees):raise ValueError('challenger overflow')
        if proposal is None or self.fees[size(proposal)]+opt.unpaid(proposal)>self.balance:
            proposal=opt.first
        self.pending=proposal
        self.our_bill+=self.fees[size(proposal)]
        self.rounds+=1
        return proposal
    def commit(self,words,*,stop=False):
        if self.pending is None or self.closed or not len(words):raise RuntimeError('invalid commit')
        if len(words)+len(self.tokens)>self.limit:raise ValueError('too long')
        p=self.pending
        for i,w in enumerate(words):
            term=(w in self.eos or len(self.tokens)+i+1==self.limit or (stop and i+1==len(words)))
            if (i==len(words)-1)!=(term or w not in p):raise ValueError('bad verification length')
            if w in p:p=p[w]
        for i,w in enumerate(words):
            self._open();self.tokens.append(w)
            self.ref_at.append(self.ref_bill);self.our_at.append(self.our_bill)
            self.peak=max(self.peak,self.our_bill-self.ref_bill)
            assert self.balance>=0
            self.closed=w in self.eos or len(self.tokens)==self.limit or (stop and i+1==len(words))
            if self.closed or w not in self.tail:self.tail=None
            else:self.tail=self.tail[w]
        self.pending=None
        if self.tail is not None:
            assert self.balance>=compile_tree(needed(self.tail,self.limit-len(self.tokens),self.eos),self.fees).cost
    def run(self,target,candidate=None):
        if not 1<=len(target)<=self.limit:raise ValueError('target')
        while not self.closed:
            t=len(self.tokens)
            tree=self.plan(candidate(tuple(self.tokens)) if candidate else None)
            block=verify(tree,target[t:],self.eos)
            self.commit(block,stop=t+len(block)==len(target))
        return self
