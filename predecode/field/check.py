"""Independent matrix orientation and reference checks before deployment."""
from attitude import *
def test():
    rng=np.random.default_rng(43300)
    worst=0.;samples=0
    for _ in range(12):
        x=rng.normal(size=(410,9,2,3))@rng.normal(size=(9,3,3))+rng.normal(size=(9,2,3))
        p=rng.permutation(9)
        R=project3(rng.normal(size=(9,3,3)))
        y=wire(x,p,R)
        a,b=measure(x,'level'),measure(y,'level')
        P,U=continuous_refit(a,b,False)
        assert np.array_equal(P,np.argsort(p))
        error=np.linalg.norm(applymap(y,P,U)-x)/np.linalg.norm(x)
        assert error<1e-8
        worst=max(worst,error)
        for i,j in enumerate(p):
            k=rng.integers(24)
            q=Q[k]
            single=sum(np.linalg.norm(e-f)**2/np.linalg.norm(e)**2 for e,f in [
                (a.grav[j],q@b.grav[i]),(a.aa[j],q@b.aa[i]@q.T),(a.gg[j],q@b.gg[i]@q.T)])
            assert abs(cost24(a,b)[j,i,k]-single)<1.e-10
            samples+=1
    print('random continuous noiseless cases',12,'max relative error',worst,'individual costs checked',samples)
if __name__=='__main__':test()
