"""Small input-independent verification of the box and witness helpers."""
from fractions import Fraction as F
import numpy as np
from box import sharp
from witness import realize


def check():
    # Two adjacent, equal windows with unknown overlap.
    assert sharp([F(1,2)]*2,[F(1,2)]*2,[0],[F(1,2)],4)==(F(1,2),1)
    # Exact overlap makes the two windows equivalent.
    assert sharp([1,1],[1,1],[1],[1],4,2)==(1,1)
    # A local contradiction.
    assert sharp([0,0],[0,0],[1],[1],4,2) is None
    # Global incompatibility, both windows would occur but cannot overlap.
    assert sharp([2,2],[2,2],[0],[0],4,2) is None
    # Every unknown coordinate permits all event rates.
    assert sharp([0]*17,[51]*17,[0]*16,[51]*16,4,51)==(0,51)
    # Zero original mass with one-count rectangular tolerance.
    args=([0]*17,[1]*17,[0]*16,[1]*16,4,51)
    assert sharp(*args)==(0,17)
    assert realize(*args,18) is None
    x=realize(*args,17)
    assert x.shape==(51,20)
    assert np.count_nonzero(x.any(axis=1))==17
    print("box API and constructive witness passed")


if __name__=="__main__":check()
