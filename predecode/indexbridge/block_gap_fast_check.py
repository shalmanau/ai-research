"""Bit-for-bit forecasts and every state mass checked against block_gap.py."""
import json, random
from fractions import Fraction as F
from pathlib import Path
from block_gap import Master
from block_gap_fast import FastCopy
from block_gap_check import strings


def all_pairs():
    seen=0
    for x in strings(4):
        stack=[(Master(x),FastCopy(x))]
        while stack:
            a,b=stack.pop()
            assert a.experts==b.experts and a.H==b.H
            assert a.errors==b.errors and a.forecast()==b.forecast()
            seen+=1
            if a.n<5:
                for t in (0,1):
                    stack.append((a.step(t),b.step(t)))
    return seen


def stress():
    rng=random.Random(92006)
    seen=0
    for m in (1,2,3,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,257):
        for density in (.1,.9):
            for alphabet in (2,4,12):
                x=rng.choices(range(alphabet),k=m)
                a,b=Master(x),FastCopy(x)
                states={(i,None):F(rng.randrange(1,300),rng.randrange(300,600))
                        for i in range(m+1) if rng.random()<density}
                for label in (0,alphabet-1,alphabet):
                    for tag in a.tags:
                        assert a._advance(tag,states,label)==b._advance(tag,states,label)
                        seen+=1
    return seen


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    result={'prefixes':all_pairs(),'weighted_transition_tables':stress()}
    print(result)
    Path('block_gap_fast_check.json').write_text(json.dumps(result,indent=2)+'\n')
