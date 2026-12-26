from pathlib import Path
import numpy as np
from compare import *
from probe import *
from score import *
def verify():
    assert score('The answer,','answer')==(1,1)
    assert score('Город!','город','ru')==(1,1)
    assert abs(score('北京','京','zh')[1]-2/3)<1e-6
    m=np.zeros((32,74),'f')
    m[:,72:]=1e4
    assert (choose(m,'att')==0).all()
    assert choose(m,'att').shape==(32,72)
    s=np.zeros((66,3));s[12,0]=2;s[15,1]=1
    assert decode(s)==(12,15)
    s[61,1]=1.7
    assert decode(s)==(12,15)
    assert decode(s,limit=60)==(12,61)
    assert interval(np.ones(6),['a','b','a','c','c','c']).tolist()==[1,1]
    ctx='The city of Minsk is growing.'
    of=[[0,3],[3,8],[8,11],[11,17],[17,20],[20,28],[28,29]]
    row={'id':'item','answers':dict(answer_start=[4],text=['city of Minsk']),'context':ctx}
    a,b=gold_boundary(row,of)
    assert (a,b)==(1,3)
    assert render((None,None,row,of,None,None),a,b)=='city of Minsk'
    print('offsets scoring window bootstrap and LM-logit exclusion OK')
    t.manual_seed(8);t.set_num_threads(1)
    rows=prepare('data','q05','dev','att')
    assert len(rows)==4
    z=fit(rows,epochs=1)
    out=predict(z,rows)
    assert [len(x) for x in out]==[len(x[0]) for x in rows]
    print('forward',len(out),sum(p.numel() for p in z.parameters()))
    # End-to-end smoke sample. Accuracy is deliberately not reported for this test.
    state=t.random.get_rng_state()
    a=predict(z,rows)
    b=predict(z,[x[:2]+(None,None,None,None) for x in rows])
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    assert t.random.get_rng_state().equal(state)
    print('question, gold text, byte offsets and token IDs excised at score inference: perfect agreement')
if __name__=='__main__':verify()
