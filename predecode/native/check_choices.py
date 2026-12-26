"""Independent long-form recomputation of every candidate vs shared causal trees."""
from choicepath import *
def example(i,n,width=4):
    rng=np.random.default_rng(433571+i)
    history=rng.integers(1,103,size=n).tolist()
    answers=[rng.integers(1,103,size=(j+2*i)%6+1).tolist() for j in range(width)]
    return Entry(i,0,i,history,answers,[max(1,len(q)-1-i%2) for q in answers],i%width,[],[],str(i))
@t.inference_mode()
def verify(m,entries,deep,lead):
    total=0;merr=0.;nm=0
    branch=Paths(entries,m.dev)
    pack=dict(branch.forward(m,max(deep),lead,deep))
    keys={k:branch.score(m,h,chunk=13) for k,h in pack.items()}
    for i,r in enumerate(entries):
        for j,seq in enumerate(r.targets):
            ids=t.as_tensor([r.inputs+seq[:-1]],device=m.dev)
            x=m.enter(ids)[0]
            if lead:
                a=x[:,:1]
                for k in range(lead):a=m.step(a,None,k)
                x=t.cat((a,x[:,1:]),1)
            for k in range(1,max(deep)+1):
                x=m.step(x,None,k-1)
                if k not in deep:continue
                take=x[0,len(r.inputs)-1:]
                front=branch.ptr[i*len(r.targets)+j]
                idx=branch.output[front:front+len(seq)]
                values=pack[k][idx]
                err=(values-take).norm(dim=1)/take.norm(dim=1)
                merr=max(merr,float(err.max()))
                assert merr<5.e-5
                q=m.unembed(m.exit(take))
                ll=-q.log_softmax(1)[t.arange(len(seq)),t.tensor(seq)]
                hit=q.argmax(-1)==t.tensor(seq,device=q.device)
                n=r.length[j]
                oracle=np.array([ll[:n].sum().item(),ll.sum().item(),hit[:n].all().item(),ll[0].item(),hit[0].item()])
                score=keys[k][i,j]
                assert np.allclose(score,oracle,rtol=4e-5,atol=5.e-5),(k,score,oracle)
                nm=max(nm,float(abs(score-oracle).max()))
                total+=len(seq)
    print('independent tokens',total,'hidden',merr,'scores',nm,flush=True)
def unit(real=False):
    from test_cache import tiny
    t.manual_seed(7337);t.set_num_threads(1)
    if real:
        model=Llama()
        verify(model,[example(0,8,2),example(1,11,2)],[8,10],0)
        verify(model,[example(2,7,2)],[8],2)
        return
    m=tiny()
    for n in (1,3,7):
        eg=[example(i,i+2) for i in range(n)]
        for w in [0,2]:verify(m,eg,[1,3,6,9,10],w)
        for e in eg:
            e.length=[1]*len(e.targets)
            e.targets=[v[:1] for v in e.targets]
        verify(m,eg,[1,4,10],0)
if __name__=='__main__':unit('real' in sys.argv)
