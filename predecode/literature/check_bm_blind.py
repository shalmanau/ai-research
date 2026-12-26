"""Independent brute-force validation of the blind BM readout, plus optional BE replay."""
import os,sys,time,json
from pathlib import Path
import numpy as np
from check_be import square,write,digest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native'))
import torch as t
from bk_blind import blind
t.set_num_threads(1)


def brute(x):
    y=x.astype(float)
    y-=y.mean(1,keepdims=True)
    y/=np.linalg.norm(y,axis=1,keepdims=True)
    # Construct every leave-one-row residual by independent least squares.
    u=[]
    for i in range(4):
        other=np.delete(y,i,0).T
        r=y[i]-other@np.linalg.lstsq(other,y[i],rcond=None)[0]
        u.append(r/(r@r))
    u=np.array(u)
    unit=u/np.linalg.norm(u,axis=1,keepdims=True)
    p=np.linalg.pinv(y)@y
    h=p.diagonal()
    hi=np.argsort(-h)
    j,k=np.triu_indices(y.shape[1],1)
    def answer(a,b):
        return np.where(u[:,a]>u[:,b],a,b)
    def best(score):
        r=np.argmax(score)
        return answer(j[r],k[r])
    dist=h[j]+h[k]-2*p[j,k]
    mask=np.isin(j,hi[:64])&np.isin(k,hi[:64])
    output={'diag':answer(*hi[:2]),'diam64':best(np.where(mask,dist,-np.inf)),
            'cert64':best(dist),'l1':best(np.abs(unit[:,j]-unit[:,k]).sum(0)),
            'row':u.argmax(1)}
    split=[]
    for second in (1,2,3):
        q=-np.ones(4)
        q[[0,second]]=1.
        v=q@y
        split.append((np.ptp(v)/np.linalg.norm(v),np.where(q>0,v.argmax(),v.argmin())))
    output['split22']=max(split,key=lambda r:r[0])[1]
    return output


def test():
    rng=np.random.default_rng(35854)
    count=0;cert=0;truths=0
    for v in (6,13,28,64,65,112,259):
        z=rng.normal(size=(24,4,v)).astype('f')
        z[:12,:,:2]*=70.
        z[12:18]=z[12:18]*.01+z[12:18,0:1]
        z[18:21]*=np.exp(rng.normal(size=(3,4,1)))
        original=z.copy()
        labels,b=blind(t.from_numpy(z))
        assert np.array_equal(original,z)
        assert tuple(b.shape)==(len(z),6,4) and b.dtype==t.long
        for i,x in enumerate(z):
            truth=brute(x)
            for name,p in zip(labels,b[i].numpy()):
                if name=='cert64' and min(p)<0:continue
                if name=='cert64':cert+=1
                assert np.array_equal(p,truth[name]),(v,i,name,p,truth[name])
                count+=1
        # Apply different random column and row permutations to every set.
        rows=np.argsort(rng.normal(size=(len(z),4)),axis=1)
        cols=np.argsort(rng.normal(size=(len(z),v)),axis=1)
        x=z[np.arange(len(z))[:,None,None],rows[:,:,None],cols[:,None,:]]
        x=x*np.exp(rng.normal(size=(len(z),4,1)))+5*rng.normal(size=(len(z),4,1))
        names,h=blind(t.from_numpy(x))
        h=h.numpy();back=cols[np.arange(len(z))[:,None,None],h]
        goal=np.take_along_axis(b.numpy(),rows[:,None,:],axis=2)
        assert names==labels and np.array_equal(np.where(h<0,-1,back),goal)
        truths+=len(z)
    # No success on repeated, singular, all-zero or insufficient-rank inputs.
    for v in (1,2,3,4,5,21,128):
        z=t.randn(9,4,v)
        z[::2,3]=z[::2,1]
        z[1::2]=0.
        assert (blind(z)[1]==-1).all()
    print('independent exact comparisons',count,'certified',cert,'permutation/scale/offset cases',truths,flush=True)
    z=t.from_numpy(rng.normal(size=(6,4,128256)).astype('f'))
    # Two random large columns can be collinear or have gaps too small for
    # certification. Check equivariance without presupposing which pair wins.
    z[:,:,:2]*=300.
    tm=time.process_time()
    keys,pred=blind(z)
    elapsed=time.process_time()-tm
    print("random scaled pair sample",pred[:,:4].tolist(),flush=True)
    # Full size, low-rank perturbation and random permutations.
    c=t.from_numpy(rng.permutation(z.shape[-1]))
    q=t.tensor([3,1,0,2])
    names,p=blind(z[:,q][:,:,c])
    assert names==keys and t.equal(t.where(p>=0,c[p],-1),pred[:,:,q])
    # Two large orthogonal column directions yield a known endpoint fixture.
    z[:,:,0]=1000.*t.tensor([1.05,.6,-1.05,-.6])
    z[:,:,1]=1000.*t.tensor([.4,-1.45,.4,-1.45])
    names,p=blind(z)
    assert (p[:,:4]>=0).all() and (p[:,:4]<2).all(),p
    print("full vocabulary",tuple(z.shape),'output',tuple(pred.shape),'CPU seconds',round(elapsed,4),flush=True)


def replay(folder):
    raw=(folder/'bindings.json').read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests['rows'])
    saved=folder/'scored.npz'
    assert digest(saved.read_bytes())=="9dec57cfda2eb4eff375c2ee5e08a77c6e803f2c2b0ab98937f1a722e4f36e1e"
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc['stats'];labels=doc['methods'].tolist()
    results=[]
    for name in ['raw@8','raw@10','az@8','raw@6','raw@7','raw@9','raw@11','raw@12','early@8','feedback@8']:
        z=scores[labels.index(name),index][:,:,6:].copy()
        want=groups[:,2:]+np.array([0,14,14,0])[None,:]
        decoders,pred=blind(t.from_numpy(z))
        for decoder,ans in zip(decoders,pred.numpy().transpose(1,0,2)):
            row=dict(method=name,decoder=decoder,n=len(z),all4=int(np.all(ans==want,axis=1).sum()),
                     rows=int((ans==want).sum()),refused=int((ans<0).any(1).sum()))
            results.append(row)
            if name in ('raw@8','raw@10','az@8'):
                print(name,decoder,row["all4"],row["rows"],row["refused"],flush=True)
    assert [r['all4'] for r in results if r['decoder']=='diam64'][:3]==[500,315,360]
    assert [r['all4'] for r in results if r['decoder']=='diag'][:3]==[390,447,489]
    write("bm-blind-replay.csv",results)


if __name__=="__main__":
    test()
    if len(sys.argv)>1:replay(Path(sys.argv[1]))
