"""Turn a time-dependent virtual value channel into one cached 1x1536 bias."""
from transmit import *
import hashlib
def build(m,cal,ig):
    V=t.as_tensor(cal['V'],device=m.dev);W=t.as_tensor(cal['weight'],device=m.dev)
    B=t.as_tensor(cal['bias'],device=m.dev)
    assert V.shape==(5,2,3,128) and W.shape==(5,2,12)
    assert t.equal(V,t.as_tensor(ig['change'][:,:,1],device=m.dev))
    assert np.array_equal(np.argsort(-ig['integrated'].sum(-1).ravel())[:4],np.ravel_multi_index(
        np.array([[0,0,1,1],[1,0,1,1],[2,0,1,1],[1,1,1,2]]).T,ig['integrated'].shape[:-1]))
    # Rank by the integrated contribution from those three occurrences only.
    shares=ig['integrated'][:3,0,1,1].sum(0)
    order=t.as_tensor(np.argsort(-shares,kind='stable'),device=m.dev)
    delta=V[:3,0,1].double().mean(0).float()
    gains=W[:3,0,4:8].double().mean(0).float()
    def lane(v,w=gains):
        z=t.zeros((12,128),device=m.dev)
        z[4:8]=w[:,None]*v[None]
        return project(m,z.flatten()[None],0)[0]
    one=lane(delta)
    base=t.zeros_like(B)
    base[:3,0]=one
    yield 'same',base
    yield 'complete',B
    yield 'negative',-base
    rng=np.random.default_rng(74425)
    for name,x in [('ones',lane(delta,t.ones_like(gains))),('first',lane(V[0,0,1])),('middle',lane(V[1,0,1])),
                    ('permuted',lane(delta[t.as_tensor(rng.permutation(128),device=m.dev)])),
                    ('all-heads',B[:3,0].mean(0))]:
        a=t.zeros_like(B);a[:3,0]=x;yield name,a
    for i in [0,1,2]:
        a=t.zeros_like(B);a[i,0]=3*one;yield 'pulse-'+str(i+4),a
    for k in (1,4,16,32,64):
        z=t.zeros_like(delta);z[order[:k]]=delta[order[:k]]
        a=t.zeros_like(B);a[:3,0]=lane(z);yield 'keep-'+str(k),a
    for f in (.5,1.5,2.,3.,4.):yield 'rate-'+str(f),base*f
    for both in (True,False):
        a=t.zeros_like(B)
        if both:a[:3]=B[:3].mean((0,1))
        else:a[:3]=B[:3].mean(0)
        yield ('single-both' if both else 'per-block'),a
    a=t.zeros_like(B);a[:3]=B[:3]
    yield 'start',a
def step(m,h,B):
    for j in (0,1):
        h=h+addend(m,h,2*j)
        h=t.cat([h[:,:1],h[:,1:]+B[:,None,j,:]],1)
        h=h+addend(m,h,2*j+1)
    return h
def simulate(m,base,experiments,end,checkpoints):
    h=base.repeat(len(experiments),1,1)
    B=t.stack([a for name,a in experiments]).repeat_interleave(len(base),0)
    for i in range(3,end):
        h=step(m,h,B[:,i-3]) if i<8 else m.step(h,None,i)
        if i+1 in checkpoints:
            for (key,_),v in zip(experiments,h.split(len(base))):yield key,i+1,v
@t.inference_mode()
def pilot():
    t.set_num_threads(1);m=model('llama','cpu')
    root=Path('reports/native')
    cal=dict(np.load(root/'transmit/noise24.npz'));ig=dict(np.load(root/'switch/noise-8.npz'))
    u=ids(m,'validation',1,48)
    plans=list(build(m,cal,ig));folder=root/'single-delta';folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'basis.npz',**dict(plans))
    z,_=m.trajectory(u,10)
    r=Recorder(m,u,m.exit(z[10]),folder,'validation',time.monotonic(),block=6)
    r.add(z[10],'base','full',10,-1)
    r.add(z[8],'base','raw',8,-1)
    for i in range(0,len(plans),6):
        for name,k,y in simulate(m,z[3],plans[i:i+6],8,[8]):
            assert error(y[:,0],z[k][:,0])<.0005
            r.add(y,'add',name,k,3)
    r.flush()
    base=r.rows[1]['kl']
    for row in r.rows:
        print(row['treatment'],'kl,nll,share',np.round([row['kl'],row['nll'],1-row['kl']/base],6))
if __name__=='__main__':pilot()
