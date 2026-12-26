from caucus.traces import *
from caucus.rules import *
from itertools import product
from collections import Counter
import copy
def vote(xs):
    ans=[x for x in xs if x]
    return Counter(ans).most_common(1)[0][0] if ans else 0
def exhaustive():
    num=0
    for m in (3,4):
        for i in range(1,m):
            opts=np.array(list(product(range(5),repeat=i)))
            c=Votes(opts,*[np.ones_like(opts)]*6)
            base=take(opts,pick(c))
            assert np.all(base==[vote(row) for row in opts])
            stable=settled(c,m-i)
            for s in product(range(5),repeat=m-i):
                assert np.all([vote(list(row)+list(s))==v or not fire for row,v,fire in zip(opts,base,stable)])
                num+=len(base)
    print('sufficient condition for exact early plurality checked on',num,'possible prefixes and suffixes')
def independence():
    d=Corpus('r1')
    r=d.batch(4)
    t=Trial(r);t.confirm()
    target=t.methods['w4/partial-1']
    assert np.all(target[:,3]>=1)
    p=copy.deepcopy(d);p.y=np.logical_not(p.y).astype(int);p.truncated=1-p.truncated
    q=Trial(p.batch(4));q.confirm()
    for k in ('partial-1','partial-repeat','partial-2'):
        a=t.methods[f'w4/{k}'];b=q.methods[f'w4/{k}']
        np.testing.assert_allclose(a[:,0]+b[:,0],1)
        np.testing.assert_array_equal(a[:,1:8],b[:,1:8])
    print('replacing all labels and failure flags leaves all three schedules unchanged')
    # Change unseen completion order and duration. No observation before first event may change.
    r=d.batch(4);a=Trial(r)
    original=r.ordered[:,0]
    future=r.end>original[:,None]
    r.end=np.where(future,original[:,None]+np.arange(4,0,-1)[None,:]*32768,r.end)
    r.rank=np.argsort(r.end,kind='stable',axis=1)
    r.ordered=np.take_along_axis(r.end,r.rank,1)
    alt=Trial(r)
    for k in Votes.__annotations__:
        np.testing.assert_array_equal(getattr(a.first_v,k),getattr(alt.first_v,k))
    np.testing.assert_array_equal(a.first_y,alt.first_y)
    print('future finish order and durations do not affect observations for',r.n,'first events')
def scalar():
    d=Corpus('r1');r=d.batch(4);t=Trial(r);t.confirm()
    vals=[]
    for I in r.tr:
        J=sorted(I,key=lambda i:d.end[i])
        i=J[0];clock=d.end[i]
        key=d.s.answer[i,-1];accept=False;reads=1;gen=d.s.gen[i,-1]
        idx=np.searchsorted(d.grid,clock,side='right')
        for u in J[1:]:
            if d.end[u]>clock and idx:
                reads+=1;gen+=d.s.gen[u,idx]
                accept|=bool(key and key==d.s.answer[u,idx])
        if not accept:
            for n in (1,2):
                j=J[n];clock=d.end[j]
                reads+=1;gen+=d.s.gen[j,-1]
                if n==1 and key and key==d.s.answer[j,-1]:break
            key=vote(d.s.answer[J[:n+1],-1])
        ok=d.y[next(x for x in J if d.s.answer[x,-1]==key),-1]
        vals.append((ok,sum(min(d.end[x],clock) for x in I),clock,reads,gen))
    np.testing.assert_allclose(np.array(vals).reshape(d.n,-1,5).mean(1),t.methods['w4/partial-1'][:,:5])
    print('scalar scheduler agrees on',len(vals),'races incl. billed reads/replies')
if __name__=='__main__':exhaustive();independence();scalar()
