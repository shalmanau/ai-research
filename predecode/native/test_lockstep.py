"""Independent one-query reference for the controlled first/others factorial."""
from lockstep import *
from test_cache import tiny
import sys
@t.inference_mode()
def check(m,u):
    arms=list(family())
    assert len(arms)==len(set(arms))==27
    base,cache=get_buffer(m,u);z,_=m.trajectory(u);bias=t.randn(1,1,m.D)*.005
    def validate(a,b):
        rel=float((a-b).norm()/b.norm())
        assert rel<.0002,(rel,a.shape,b.shape)
        errors.append(rel)
    errors=[]
    validate(base,z[10])
    seed=u.clone()
    seed[:,-2:]=(u[:,-2:]+19)%len(m.E)
    m2,c2=get_buffer(m,seed)
    validate(m2[:,:-2],base[:,:-2])
    fast=replay(m,u,cache,arms,1,bias)
    truth=replay(m,u,cache,arms,1,bias,True)
    validate(fast[0],z[8][:,1:])
    for a,b in zip(fast,truth):validate(a,b)
    cuts=[1,3,u.shape[1]-1]
    for cut in cuts:validate(replay(m,u,cache,arms,cut,bias),fast[:,:,cut-1:])
    validate(replay(m,seed,c2,arms,1,bias)[:,:,:-2],fast[:,:,:-2])
    for cut in cuts:
        # Advance all earlier positions by two native iterations. There is only one row left.
        x=t.cat([z[2][:,:cut],z[0][:,cut:cut+1]],dim=1)
        for i in range(8):x=m.step(x,None,i)
        validate(x[:,-1],fast[3,:,cut-1])
    print('max relative',max(errors),'checks',len(errors),'comparisons',len(arms),
          'different future',seed[:,-2:].ne(u[:,-2:]).all().item())
if __name__=='__main__':
    t.manual_seed(802024);t.set_num_threads(1)
    if 'real' in sys.argv:check(Llama(),t.randint(0,2000,(1,8)))
    else:
        for i in range(3):check(tiny(),t.randint(0,103,(2,11+i)))
