from guard.tree_policy import *
from guard.certificate import verify
from guard.online import Table
import random,sys
def exercise(lex):
    rng=random.Random(265410);count=bonus=0
    for t in range(90):
        alphabet=rng.randrange(1,9)
        v=rng.sample(range(11,33),alphabet)
        p=[rng.choice(v) for _ in range(rng.randrange(1,12))]
        y=[rng.choice(v) for _ in range(rng.randrange(3,120))]
        eos=(y[-1],) if t%2 else ()
        if eos:y=y[:y.index(eos[0])+1]
        for mode in POLICIES:
            k=0;z=Policy(mode,p,lex)
            while k<len(y):
                tree=z.plan(len(y)-k,eos)
                if mode not in CLOSE:assert size(tree)<=8
                else:assert size(tree)<=20
                ws=verify(tree,y[k:],eos)
                k+=len(ws)
                z.commit(ws,k==len(y))
            q=audit(p,y,lex,mode,z.ends,eos)
            if mode in CLOSE:assert z.refreshes==len(y)
            count+=len(y)
            bonus+=z.changes
    print('tests',90*len(POLICIES),'tokens',count,'productive residuals',bonus)
if __name__=='__main__':exercise(Table(sys.argv[1]))
