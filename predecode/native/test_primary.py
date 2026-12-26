from primary import *
from test_cache import tiny
import tempfile
def test():
    t.manual_seed(119)
    t.set_num_threads(1)
    m=tiny()
    with tempfile.TemporaryDirectory() as home:
        for i,name in enumerate(['noise24','train24','shared24','repeated24','same24']):
            mode=['separate','second','shared','turn','separate'][i]
            u=t.randint(103,(1,12))
            sched=fit_case(m,8,u,mode=mode,maxiter=3,show=False)
            np.savez(Path(home)/(name+'.npz'),role=0,mode='separate',table=sched.numpy())
        for mode in SCENES:
            tab=fit_case(m,8,u,mode=mode,maxiter=2,show=False)
            assert tab.shape==(8,4,2) and t.isfinite(tab).all()
        beta=calibrate(m,u,t.as_tensor(fromfile(Path(home)/'noise24.npz')))
        (Path(home)/'temperatures.json').write_text(json.dumps(beta))
        from temp_control import beta as invert
        A=t.randn(4,17)
        assert abs(invert(A,A*2.)-.5)<1.e-6
        extra=Extras(home,'cpu')
        samples=[Entry(i,str(i),0,0,list(range(11+j)),7+j//2,4,0) for i,j in enumerate([1,4,0,9])]
        with t.no_grad():
            methods,w,k=measure_batch(m,samples,extra=extra)
            print('methods',methods,k.shape,flush=True)
            assert len(methods)==21
            for i,item in enumerate(samples):
                z,comp,v=measure_batch(m,[item],extra=extra)
                assert methods==z and np.allclose(w[i],comp[0],atol=2.e-4)
            inp,take,y=padded(samples,'cpu')
            h=m.enter(inp)[0]
            sizes=t.tensor([p.prefix for p in samples])
            full=taps(m,h,8,'prompt',sizes=sizes)
            for i,T in enumerate(sizes.tolist()):
                prefix=h[i:i+1,:T]
                ref=taps(m,prefix,8,'last')
                assert t.allclose(full[i,:T],ref[0],atol=3.e-6,rtol=3.e-5)
                for j in range(T,len(samples[i].sequence)):
                    causal=taps(m,h[i:i+1,:j],8,'prompt',sizes=sizes[i:i+1])
                    assert t.allclose(full[i,:j],causal[0],atol=3.e-6,rtol=3.e-5)
        print('all independent and batched readings agree')
if __name__=='__main__':test()
