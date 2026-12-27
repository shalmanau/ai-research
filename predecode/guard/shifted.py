"""CR. Transform a deterministic, mistake-driven predictor into an unsynchronized predictor.
Symbols and the learner's states must be hashable. States are immutable.
"""
from collections import Counter
EMPTY=object()
BASE=20
RHO_NUM,RHO_DEN=457,760  # (1+3/20+1/19)/2

class Identity:
    start=()
    def predict(self,state,x):return x
    def train(self,state,x,a):return state

class Dictionary:
    """By default an unknown key copies itself. Each first error learns a new name."""
    start=frozenset()
    def predict(self,state,x):
        return dict(state).get(x,x)
    def train(self,state,x,a):
        z=dict(state);z[x]=a
        return frozenset(z.items())

class Threshold:
    """Binary search over an ordered set of possible thresholds."""
    def __init__(self,m):
        self.start=(0,m)
    def predict(self,state,x):
        lo,hi=state
        return int(x>=(lo+hi)//2)
    def train(self,state,x,a):
        lo,hi=state
        # A wrong label on an impossible branch can make the version space empty.
        # Keep the old state in that case, since the off-model transition is arbitrary.
        if a==1:hi=min(hi,x)
        else:lo=max(lo,x+1)
        return (lo,hi) if lo<=hi else state

class Shifted:
    def __init__(self,objects,model,cap=None):
        if cap is not None and cap<0:raise ValueError('negative budget')
        self.x=tuple(objects);self.learner=model
        self.cap=cap
        self.states={(0,model.start):0}
        self.n=self.mistakes=0;self.peak=1
    def votes(self):
        z=Counter()
        if not self.states:return z
        m=max(self.states.values())
        for (i,s),cost in self.states.items():
            if i<len(self.x):
                a=self.learner.predict(s,self.x[i])
                z[a]+=BASE**(m-cost)
        return z
    def predict(self):
        z=self.votes()
        # Iteration order resolves a tie deterministically, without an alphabet order.
        return max(z,key=z.get) if z else EMPTY
    def check_mass(self):
        if not self.states:return True
        k=max(self.states.values())
        p=sum(BASE**(k-v) for v in self.states.values())
        return p*RHO_DEN**self.mistakes<=BASE**k*RHO_NUM**self.mistakes
    def feed(self,a,audit=False):
        if a is EMPTY:raise ValueError('reserved symbol')
        guess=self.predict();self.n+=1;self.mistakes+=int(guess!=a)
        y={};n=len(self.x)
        def put(i,s,c):
            if self.cap is None or c<=self.cap:
                u=(i,s)
                if u not in y or c<y[u]:y[u]=c
        L=self.learner
        for (j,s),c in self.states.items():
            if j<n and L.predict(s,self.x[j])==a:
                put(j+1,s,c)
                continue
            if self.cap is not None and c>=self.cap:continue
            put(j,s,c+1)
            if j==n:continue
            put(j+1,s,c+1)
            stop=n if self.cap is None else min(n,j+self.cap-c+1)
            for i in range(j,stop):
                if L.predict(s,self.x[i])==a:
                    # Delete i-j, then copy one item. The learner is conservative.
                    put(i+1,s,c+i-j)
                elif self.cap is None or c+i-j<self.cap:
                    put(i+1,L.train(s,self.x[i],a),c+i-j+1)
        self.states=y
        self.peak=max(self.peak,len(y))
        if audit:
            assert self.check_mass()
            if self.cap is not None:assert len(y)<2*5**self.cap
        return guess
    def clone(self):
        t=Shifted(self.x,self.learner,self.cap);t.states=self.states
        t.n,t.mistakes,t.peak=self.n,self.mistakes,self.peak
        return t
    def draft(self,w):
        t=self.clone();arr=[]
        for _ in range(w):
            a=t.predict()
            if a is EMPTY:break
            arr.append(a);t.feed(a)
        return arr

def prefix_costs(x,y):
    # Independent textbook Levenshtein rows. Trailing input is free.
    z=list(range(len(x)+1));out=[0]
    for v in y:
        a=[z[0]+1]
        for j,c in enumerate(x):
            a.append(min(z[j+1]+1,a[j]+1,z[j]+int(v!=c)))
        z=a;out.append(min(z))
    return out

def demo():
    x=''.join('abcde'[(7*i+i*i//31+i//7)%5] for i in range(6000))
    z=x.translate(str.maketrans('ab','xy'))
    y=z[:101]+'Q'+z[101:1337]+z[1338:3550]+'!'+z[3551:]
    # Two distinct substitutions and three point edits. No tag positions or map supplied.
    t=Shifted(x,Dictionary(),5)
    for a in y:t.feed(a)
    assert t.states and 100*t.mistakes<=589*5 and t.check_mass()
    print('tokens',len(y),'position-wise changes before corruption',sum(a!=b for a,b in zip(x,z)),
          'actual mistakes',t.mistakes,'bound',int(5.89*5),'peak states',t.peak)
if __name__=='__main__':demo()
