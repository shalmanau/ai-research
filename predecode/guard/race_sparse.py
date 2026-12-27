"""CL. Optional sparse records on exactly the CK random tapes. Only aggregates, no token IDs."""
import numpy as np
from guard import race
LIMITS=(1,2,4,8,16,32,64,128,256)
LEVELS=(90,95,99)
def small(values,k):
    cut=np.partition(values,k-1)[k-1]
    ids=np.flatnonzero(values<cut)
    ties=np.flatnonzero(values==cut)
    slots=np.concatenate((ids,ties[:k-len(ids)]))
    return slots[np.lexsort((slots,values[slots]))]
def retain(p,q,y,e):
    pick=small(-q,min(len(q),256))
    z=q[pick]
    timer=e[pick]/z
    cumulative=z.cumsum()
    found=np.flatnonzero(pick==y)
    rank=len(q)+1 if not len(found) else int(found[0])+1
    # Compare using IDs, not q-rank, for clock ties.
    clock=e[y]/q[y]
    before=((timer<clock)|((timer==clock)&(pick<y))).cumsum()
    mass=np.minimum(p[pick],z).cumsum()
    def outcome(k):
        j=min(k,len(q))-1
        return [float(min(1.,cumulative[j])),float(min(1.,mass[j])),65 if rank>j+1 else min(65,1+int(before[j]))]
    levels=[min(len(z),int(cumulative.searchsorted(t/100,side='left'))+1) for t in LEVELS]
    times=e/q
    top=small(times,min(len(q),9))
    return dict(cut=[outcome(k) for k in LIMITS],mass=[outcome(k) for k in levels],counts=levels,
            times=[round(float(t),8) for t in times[top]],rates=[round(float(t),9) for t in q[top]])
def compare(label,pos,a,b,temp=.8,extra=True):
    y,item=race.compare(label,pos,a,b,temp,extra)
    p=race.probability(a,temp);q=race.probability(b,temp)
    e=race.clocks(label,pos,len(p))
    item.update(retain(p,q,y,e))
    return y,item
def test():
    rng=np.random.default_rng(59183);checked=0
    for v in (2,3,7,9,65,257,651):
        for trial in range(60):
            a=rng.standard_normal(v);b=rng.standard_normal(v).round(1)
            p=race.probability(a);q=race.probability(b)
            e=rng.standard_exponential(v)
            y=int((e/p).argmin())
            x=retain(p,q,y,e)
            ix=np.lexsort((np.arange(v),-q))
            for k,(b,m,r) in zip(LIMITS,x['cut']):
                known=ix[:k]
                expect=sorted(known,key=lambda j:(e[j]/q[j],j))
                rank=expect.index(y)+1 if y in expect else 65
                assert r==min(rank,65)
                assert abs(b-q[known].sum())<1.e-10
                assert abs(m-np.minimum(p[known],q[known]).sum())<1.e-10
                checked+=1
    print('sparse lookup, ties, clocks and sums',checked)
if __name__=='__main__':test()
