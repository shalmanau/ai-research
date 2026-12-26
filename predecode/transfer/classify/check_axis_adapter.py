"""Small independent checks for variable-budget deployment on generated maps."""
from axis_adapter import calibrate,adaptive_calibrate,template
import numpy as np


def main():
    rng=np.random.default_rng(952731)
    for h,w,c in ((2,1,1),(4,8,7),(8,8,24),(4,4,48)):
        ref=rng.standard_normal((512,h,w,c),dtype='float32')
        positions=np.arange(h*w)
        L=(h*w).bit_length()-1
        new_order=rng.permutation(L)
        source=np.zeros_like(positions)
        for k,b in enumerate(new_order):source|=((positions>>k)&1)<<b
        source^=int(rng.integers(h*w))
        indices=np.argsort(source)
        target=ref[:16].reshape(16,-1,c)[:,indices].reshape(16,h,w,c)
        prior=template(ref)
        expected=[calibrate(prior,target[:n]) for n in (1,4,16)]
        for threshold in (0,1,4,16,128,np.inf):
            consumed=[]
            def sample():
                for x in target:
                    consumed.append(1)
                    yield x
            answer,n=adaptive_calibrate(prior,sample(),threshold)
            idx=next((i for i,k in enumerate((1,4)) if expected[i].gap*k*h*w/4>=threshold),2)
            assert len(consumed)==n==(1,4,16)[idx] and answer==expected[idx], (n,idx,threshold,answer,expected[idx])
        assert adaptive_calibrate(prior,target)[1] in (1,4,16)
        try:
            adaptive_calibrate(prior,target[:1],np.inf)
            raise AssertionError('short input incorrectly accepted')
        except ValueError as ex:assert 'ran out' in str(ex)
        print(h,w,c,'passed')

if __name__=='__main__':main()
