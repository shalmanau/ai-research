"""Guard against information leaks and check the accounting in the four-fold pilot."""
from thought.score import *
import copy,tempfile

def examples(n=128):
    g=np.random.default_rng(7441)
    for i in range(n):
        pos=i%2;dt='arc' if i%4<2 else 'gsm'
        eps=float(g.normal(scale=.02))
        def branch(v):return dict(log=np.array([v,0.,-1.,-2.]),summary=[.51,.1,.13,.01,.3,1,.96])
        tr={}
        for ck in [48,120,192]:
            hit=int((ck==192)==bool(pos)) if ck!=120 else int(g.integers(2))
            others={k:branch(.02+eps) for k in ('r2','r3','r4','plain','mirror','other','key','value','neutral','challenge')}
            if ck==48:others['shift']=branch(-1.5 if pos else .02+eps)
            tr[str(ck)]=dict(used=ck,hit=hit,tokenhit=hit,format=1,cost=1,ended=0,
                             branches=others,gate=[.1,.2,.3,.4])
        yield dict(id=i,model='14',domain=dt,sha=hashlib.sha256(str(i).encode()).hexdigest(),length=88,trace=tr)
def main():
    rows=list(examples())
    with tempfile.TemporaryDirectory() as loc:
        p=report(rows,Path(loc)/'probe')
    assert auc(np.array([-1,-1,1,1]),np.array([.5,.5,.5,.5]))==.5
    assert (p['shift']['hit'].mean()>p['native']['hit'].mean()+.17 and
            p['shift']['price'].mean()<p['120']['price'].mean()*1.14)
    assert np.all(p['shift']['price']>p['48']['price'])
    for row in rows[:8]:
        q=copy.deepcopy(row); q['trace'].pop('192');q['trace'].pop('120')
        q['trace']['48'].pop('hit')
        assert features(row)==features(q)
        early=bill(row,48)
        assert np.isclose(bill(row,48,'shift')-early,flop(row,row['length']+48,7,4))
    print('synthetic expected directional uplift recovered, costs and no-lookahead verified')
if __name__=='__main__':main()
