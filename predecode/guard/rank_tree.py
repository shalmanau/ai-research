"""Offline training and causal rank-only tree planning. All model calls are replay counts."""
from collections import Counter,defaultdict
from pathlib import Path
import math,csv,heapq,itertools,sys
DEPTH=16
# Byte 65 is a censored rank, never a feasible guess in any learned tree.
class Record:
    def __init__(self,z):
        self.uid=z['id'];self.g=int(z['task']);self.j=int(z['order'])
        self.y=bytes.fromhex(z['ranks'])
        assert len(self.y)==int(z['tokens'])<=256
        assert min(self.y)>=1 and max(self.y)<=65
def read(file):
    with open(file) as f:rows=[Record(z) for z in csv.DictReader(f)]
    assert len({q.uid for q in rows})==len(rows)
    assert all(4*a.j+a.g==i for i,a in enumerate(rows))
    return rows[:len(rows)//4*4]
def order(w):return len(w),w
def states(y,L):
    x=0;m=(1<<L)-1
    for a in y:
        yield x
        x=((x<<1)|(a==1))&m
def table(y,L,pol):return [pol[s] for s in states(y,L)]
def feasible(tree,capacity):
    t=set(tree)
    return len(t)==len(tree)<=capacity and all(max(x)<=64 and (len(x)==1 or x[:-1] in t) for x in t)
def hit(y,i,tree):
    d=0
    while i+d+1<len(y) and y[i:i+d+1] in tree:d+=1
    return d+1
def replay(y,trees):
    out=[0]*len(y);u=n=nodes=depth=0
    while u<len(y):
        t=trees[u];nodes+=len(t);depth+=max(map(len,t),default=0);n+=1
        h=hit(y,u,t)
        out[u:u+h]=[n]*h;u+=h
    return out,nodes,depth
def potential(y,trees):
    v=[0]*(len(y)+1)
    for i in range(len(y)-1,-1,-1):v[i]=1+v[i+hit(y,i,trees)]
    return v
def protect(y,trees,base,K,initial=0,cap=None):
    """Streaming reference accounting at a common node budget. Only the single hit() reads ahead."""
    n=len(y);out=[0]*n
    unused=initial;forced=0;calls=0;nodes=0;depth=0;u=0;tail=None
    while u<n:
        if tail is None:tail=base[u]
        t=trees[u]
        if unused==0 and not tail.issubset(t):
            forced+=1
            q=set(tail)
            for x in sorted(t,key=order):
                if len(q)==K:break
                q.add(x)
            assert feasible(q,K)
            t=q
        nodes+=len(t);depth+=max(map(len,t),default=0)
        calls+=1
        h=hit(y,u,t)
        unused-=1
        for j in range(u,u+h):
            if tail is None:tail=base[j]
            a=y[j:j+1]
            if j+1==n or a not in tail:
                unused+=1;tail=None
            else:
                tail=frozenset(v[1:] for v in tail if len(v)>1 and v.startswith(a))
            out[j]=calls
        if cap is not None:unused=min(unused,cap)
        assert unused>=0
        u+=h
    return out,nodes,depth,forced
def product_table(training,K,L=0,pseudo=32,consistent=True):
    """Conditional rank distribution. A simulated child may advance the same Markov state."""
    full=Counter();buckets=defaultdict(Counter)
    n=1<<L
    for t in training:
        for i,s in enumerate(states(t.y,L)):
            r=t.y[i]
            buckets[s][r]+=1;full[r]+=1
    st=sum(full.values())
    prob={}
    for s in range(n):
        total=sum(buckets[s].values())
        p={r:(buckets[s][r]+pseudo*(full[r]+.1)/(st+6.5))/(total+pseudo) for r in range(1,65)}
        prob[s]=sorted(p.items(),key=lambda z:(-z[1],z[0]))
    def top(s):
        heap=[];taken=[]
        def add(log,w,x,j):
            if j>=min(K,64) or len(w)>=DEPTH:return
            r,p=prob[x][j]
            t=w+bytes([r]);heapq.heappush(heap,(log-math.log(p),len(t),t,log,x,j))
        add(0.,b'',s,0)
        while len(taken)<K:
            cost,d,path,before,x,j=heapq.heappop(heap)
            taken.append(path)
            add(before,path[:-1],x,j+1)
            child=((x<<1)|(path[-1]==1))&(n-1) if consistent else x
            add(cost,path,child,0)
        return frozenset(taken)
    return {i:top(i) for i in range(n)}
def counts(training,L):
    global_c=Counter();loc=defaultdict(Counter)
    for t in training:
        y=t.y
        for i,s in enumerate(states(y,L)):
            for d in range(1,min(DEPTH,len(y)-i)+1):
                if y[i+d-1]>64:break
                x=y[i:i+d];global_c[x]+=1;loc[s][x]+=1
    return global_c,loc
def empirical(tables,K,L,scale=.003):
    general,local=tables
    popular=sorted(general,key=lambda u:(-general[u],len(u),u))[:K]
    def pick(s):
        # If a string has zero local count and global rank worse than K it cannot win.
        allp=set(popular).union(local[s]);f=local[s]
        best=heapq.nsmallest(K,allp,key=lambda u:(-f[u]-scale*general[u],len(u),u))
        return frozenset(best)
    return {s:pick(s) for s in range(1<<L)}

def knapsack(score,K):
    """Exact prefix-closed cardinality knapsack over all paths of positive observed value and ancestors."""
    children=defaultdict(set)
    for w,a in score.items():
        if a<=0:continue
        while w and w not in children[w[:-1]]:
            children[w[:-1]].add(w);w=w[:-1]
    def solve(x):
        # d[t] stores (value, tuple of selected paths) at exactly t selected nodes.
        initial=(score.get(x,0.),(x,)) if x else (0.,())
        d=[None,initial] if x else [initial]
        for path in sorted(children[x]):
            other=solve(path)
            temp=d+[None]*min(len(other)-1,K+1-len(d))
            for i,a in enumerate(d):
                if a is None:continue
                for j in range(1,min(K-i+1,len(other))):
                    b=other[j]
                    if b is None:continue
                    gain=a[0]+b[0];old=temp[i+j]
                    if old is None or old[0]<gain:
                        temp[i+j]=(gain,a[1]+b[1])
            d=temp
        return d
    solutions=solve(b'')
    val,q=max((t for t in solutions if t is not None),key=lambda p:(p[0],len(p[1])))
    assert feasible(q,K)
    return frozenset(q),val

def advantage(training,K,L,base,training_counts,scope='all',smoothing=.01):
    """Value gained by the d-th matched edge is V(i+d)-V(i+d+1)."""
    full=Counter();localscore=defaultdict(Counter)
    for rec in training:
        y=rec.y;trees=table(y,L,base);v=potential(y,trees)
        u=0
        for i,s in enumerate(states(y,L)):
            selected=(i==u)
            if selected:u+=hit(y,i,trees[i])
            if not selected and scope=='starts':continue
            for d in range(1,min(DEPTH,len(y)-i-1)+1):
                if y[i+d-1]>64:break
                x=y[i:i+d]
                r=v[i+d]-v[i+d+1]
                full[x]+=r;localscore[s][x]+=r
    # Positive-gain paths may require zero- or negative-reward ancestors.
    # Restrict score regularization to paths with at least two training occurrences.
    pool={x for x,c in training_counts[0].items() if c>=2}
    def choose(s):
        v=localscore[s]
        reward={x:v[x]+smoothing*full[x] for x in pool}
        q,val=knapsack(reward,K)
        if len(q)<K:
            q=set(q)
            for w in sorted(base[s],key=order):
                if len(q)==K:break
                q.add(w)
            q=frozenset(q)
        return q
    return {s:choose(s) for s in range(1<<L)}
def lag(t,L):
    """Number of one-token transitions losing at least one path."""
    marks=0
    for i,tree in t.items():
        bad=set()
        for w in tree:
            if len(w)<=1:continue
            nxt=((i<<1)|(w[0]==1))&((1<<L)-1)
            if w[1:] not in t[nxt]:bad.add(w[0])
        marks+=len(bad)
    return marks
def fit(training,K,L,cache):
    raw=cache[0];stateful=cache[L]
    v={};v['chain']=(0,{0:frozenset(b'\x01'*k for k in range(1,K+1))})
    v['iid']=(0,product_table(training,K))
    v['window']=(0,empirical(raw,K,0))
    mark=product_table(training,K,L)
    v['factor']=(L,mark)
    v['fixed_prob']=(L,product_table(training,K,L,consistent=False))
    v['conditional']=(L,empirical(stateful,K,L))
    v['miss']=(0,{0:frozenset(b'\x40'*k for k in range(1,min(K,DEPTH)+1))})
    v['value']=(L,advantage(training,K,L,mark,stateful))
    v['onpolicy']=(L,advantage(training,K,L,mark,stateful,scope='starts'))
    for mode,(l,pol) in v.items():
        assert all(feasible(q,K) for q in pol.values())
        if mode in ('iid','window','factor','chain'):assert lag(pol,l)==0
    return v
def evaluate(valid,pol,K):
    results=[]
    for rec in valid:
        y=rec.y
        def seq(mode):
            l,t=pol[mode]
            return table(y,l,t)
        ref=seq('window')
        base,*_=replay(y,ref)
        for label,(l,r) in pol.items():
            z=seq(label)
            raw=lag(r,l)
            # Compare against a stronger static empirical model, both with and without a budget guard.
            for control in (0,1):
                if control:
                    step,p,d,must=protect(y,z,ref,K)
                    assert max(a-b for a,b in zip(step,base))<=0
                else:
                    step,p,d=replay(y,z);must=0
                results.append(dict(id=rec.uid,order=rec.j,task=rec.g,n=len(y),K=K,
                         L=l,mode=label,guard=control,calls=step[-1],ref=base[-1],nodes=p,
                         depth=d,forced=must,lag=raw,gap=max(a-b for a,b in zip(step,base))))
    return results
def report(rows,part):
    combos=sorted({(x['K'],x['guard'],x['mode']) for x in rows})
    for k,g,m in combos:
        if g and m not in ('conditional','onpolicy','value','miss','factor'):continue
        zz=[x for x in rows if (x['K'],x['guard'],x['mode'])==(k,g,m)]
        savings=[]
        for task in range(4):
            q=[x for x in zz if x['task']==task]
            savings.append(100*(1-sum(x['calls'] for x in q)/sum(x['ref'] for x in q)))
        print(k,m,g,round(sum(savings)/4,3),'lag',zz[0]['lag'],'gap',max(x['gap'] for x in zz),
            'loss',sum(x['calls']>x['ref'] for x in zz),'calls',sum(x['calls'] for x in zz),flush=True)
    with Path('results/ca-'+part+'.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def analyze(file,test=None,L=3):
    training=read(file)
    if test:valid=read(test)
    else:
        valid=[x for x in training if x.j>=16]
        training=[x for x in training if x.j<16]
    assert len(training)>=64 and not set(x.uid for x in training).intersection(x.uid for x in valid)
    assert valid
    print('train',len(training),'eval',len(valid),'tokens',sum(len(x.y) for x in valid),flush=True)
    raw={l:counts(training,l) for l in (0,L)}
    rows=[]
    for K in (4,8,16,32):
        p=fit(training,K,L,raw)
        rows+=evaluate(valid,p,K)
        print('budget',K,'done',flush=True)
    report(rows,'test' if test else ('dev-fit-'+str(len(valid))))
if __name__=='__main__':analyze(*sys.argv[1:])
