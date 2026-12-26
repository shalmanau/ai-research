"""Low-overhead immutable n-gram lookup and an online exact call-budget controller."""
from collections import defaultdict
from pathlib import Path
import numpy as np
MASK=(1<<54)-1
def key(tokens):
    k=0
    for v in tokens[-3:]:k=(k<<18)+v+1
    return k
class Table:
    def __init__(self,path):
        data=np.fromfile(path,dtype=[('key','<u8'),('token','<i4'),('hits','<u4'),('total','<u4')])
        self.rows=dict(zip(data['key'].tolist(),zip(data['token'].tolist(),data['hits'].tolist(),data['total'].tolist())))
        assert len(self.rows)==len(data)
    def next(self,k):
        return self.rows.get(k) or self.rows.get(k&((1<<36)-1)) or self.rows.get(k&((1<<18)-1))
    def extend(self,k,prefix,w):
        out=list(prefix)
        for t in prefix:k=((k<<18)+t+1)&MASK
        while len(out)<w:
            step=self.next(k)
            if step is None:break
            out.append(step[0]);k=((k<<18)+step[0]+1)&MASK
        return out
class Session:
    def __init__(self,mode,prompt,lex,width=4):
        self.lex=lex;self.mode=mode;self.w=width
        self.credit=int(mode in ('safe','plus','bad_safe','safe_bank'))
        self.cap=1 if mode in ('safe','bad_safe','safe_bank') else (0 if mode=='zero' else None)
        self.words=[];self.pos=defaultdict(list)
        self.forced=0;self.verified=0;self.completed=0
        self.ref=[];self.ends=[];self.offset=len(prompt)
        self.tail=None
        self.guarded=mode in ('safe','zero','plus','reinvest','bad_safe','safe_bank')
        for v in prompt:self.feed(v)
    def feed(self,t):
        self.pos[t].append(len(self.words))
        self.words.append(t)
    def local(self):
        x=self.words;r=len(x);best=0;start=r
        for j in reversed(self.pos[x[-1]][:-1]):
            n=1
            while n<64 and j>=n and x[r-1-n]==x[j-n]:n+=1
            if n>best:
                start=j+1;best=n
                if best==64:break
        return x[start:start+self.w],best
    def plan(self):
        if self.mode in ('single','serial_fixed'):return []
        local,n=self.local()
        if self.mode in ('deep','trim'):return local
        if self.guarded and self.tail is None:self.tail=local.copy()
        k=key(self.words)
        if self.mode=='bad_safe':q=[0]*self.w
        elif self.mode in ('bank','safe_bank'):q=self.lex.extend(k,[],self.w)
        elif self.mode=='always':q=self.lex.extend(k,local,self.w)
        else:
            a=self.lex.next(k);conf=0. if a is None else a[1]/(a[2]+1.25)
            use=(n>=3 or a is None or (n==2 and conf<.64) or (n==1 and conf<.20))
            q=self.lex.extend(k,local if use else [],self.w)
        if self.guarded and self.credit==0 and q[:len(self.tail)]!=self.tail:
            self.forced+=1
            q=self.tail.copy() if self.mode=='bad_safe' else self.lex.extend(k,self.tail,self.w)
        return q
    def commit(self,block,terminal):
        self.verified+=1
        self.ends.append(len(self.words)-self.offset+len(block))
        if not self.guarded:
            for t in block:self.feed(t)
            return
        self.credit-=1
        for i,t in enumerate(block):
            if self.tail is None:self.tail=self.local()[0]
            self.feed(t)
            if not self.tail or self.tail[0]!=t or (terminal and i==len(block)-1):
                self.completed+=1;self.credit+=1
                self.tail=None;self.ref.append(len(self.words)-self.offset)
            else:self.tail=self.tail[1:]
        if self.cap is not None:self.credit=min(self.cap,self.credit)
        assert self.credit>=0
    def audit(self):
        if not self.guarded:return False
        assert self.tail is None and self.verified==len(self.ends)
        assert self.completed==len(self.ref)
        lim=int(self.mode in ('safe','plus','bad_safe','safe_bank'))
        assert self.verified<=self.completed+lim
        assert max(np.searchsorted(self.ends,np.arange(1,self.ends[-1]+1))-
                   np.searchsorted(self.ref,np.arange(1,self.ends[-1]+1)))<=lim
        return True
def simulate(mode,prompt,continuation,lex,width=4):
    opt=Session(mode,prompt,lex,width)
    k=0
    while k<len(continuation):
        q=opt.plan();z=k
        for word in q:
            if z>=len(continuation) or continuation[z]!=word:break
            z+=1
        z=min(z+1,len(continuation))
        opt.commit(continuation[k:z],z==len(continuation))
        k=z
    opt.audit()
    return opt
