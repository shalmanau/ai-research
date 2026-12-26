"""One fixed three-pulse bias, varying only its signed coefficient."""
from common_signal import *
from scheduler_controls import early
from codebook import pool
import hashlib,sys
def make_packet(store,dev='cpu'):
    vals=dict(np.load(Path(store)/'transmit/noise24.npz'))
    V=vals['V'][:3,0,1].astype('d').mean(0)
    W=vals['weight'][:3,0,4:8].astype('d').mean(0)
    return t.as_tensor(np.r_[V,W].astype('<f4'),device=dev)
def expand(m,q):
    assert q.shape==(132,) and t.isfinite(q).all()
    z=t.zeros((12,128),device=m.dev)
    z[4:8]=q[-4:,None]*q[:128]
    return project(m,z.reshape(1,-1),0).flatten()
def apply(m,h,d,kind='standard'):
    assert d.shape==(len(h),m.D)
    for j in (0,1):
        h=h+addend(m,h,2*j)
        if j==0 or kind=='both':
            if kind=='sender':h=t.cat([h[:,:1]+d[:,None],h[:,1:]],1)
            elif kind=='all':h=h+d[:,None]
            else:h=t.cat([h[:,:1],h[:,1:]+d[:,None]],1)
        h=h+addend(m,h,2*j+1)
    return h
def sweep(m,z,cases,steps,cap=8):
    n=len(z[0]);f=max(1,cap//n)
    for kind in sorted(set(k[1] for k in cases)):
        group=[q for q in cases if q[1]==kind]
        start=5 if kind=='late' else 3
        assert min(steps)>start
        for l in range(0,len(group),f):
            chosen=group[l:l+f]
            h=z[start].repeat(len(chosen),1,1)
            vector=t.stack([c for _,_,c in chosen]).repeat_interleave(n,0)
            for i in range(start,max(steps)):
                if i<start+3:h=apply(m,h,vector,kind)
                else:h=m.step(h,None,i)
                if i+1 in steps:
                    for part,(name,_,_) in zip(h.split(n),chosen):yield name,i+1,part
def addstats(m,u,ref,h):
    y=m.exit(h)
    a=readout(m,ref,u,y[None])[0]
    b=F.cosine_similarity(ref[:,4:-1],y[:,4:-1],-1)
    return np.concatenate([a,b.cpu().numpy()[...,None]],-1)
def checkpoint(dest,key,records,obs):
    np.savez_compressed(dest/(key+'.npz'),stats=np.stack(obs),methods=np.array([(r['method'],str(r['k'])) for r in records]))
    write(dest/(key+'.csv'),records)
def row(name,k,x):
    a,b,c,d,e=x.mean((0,1),dtype='d')
    return dict(method=name,k=k,blocks=len(x),positions=x.shape[0]*x.shape[1],agree=100*a,accuracy=100*b,nll=c,kl=d,cos=e)
@t.inference_mode()
def development(dev='cpu',dest='reports/native/dose',n=4,T=128,offset=4900,light=False):
    m=model('llama',dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    u=ids(m,'validation',n,T,offset=offset)
    root=Path('reports/native');q=make_packet(root,dev)
    raw=q.cpu().numpy().astype('<f4').tobytes()
    (dest/'dose.f32').write_bytes(raw)
    print('packet',len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
    d=expand(m,q)
    reference=t.as_tensor(np.load(root/'single-delta/basis.npz')['same'][0,0],device=dev)
    assert t.allclose(d,reference,atol=.00005)
    z,_=m.trajectory(u,14)
    goal=m.exit(z[10]);steps=list(range(6,15));r=[];a=[]
    data=[-3.,3.,1.5,-1.5,-4.5,4.5,-6.,6.,-1.,1.,-2.,2.,4.,-4.]
    if light:data=data[:2]
    cases=[(str(x),'standard',x*d) for x in data]
    key='dev'
    t0=time.monotonic()
    def submit(name,k,h):
        x=addstats(m,u,goal,h)
        a.append(x);r.append(row(name,k,x))
        if k==max(steps):
            checkpoint(dest,key,r,a)
            last=r[-len(steps):];best=min(last,key=lambda q:q['kl'])
            print(name,best['k'],np.round([z['kl'] for z in last],4),round(time.monotonic()-t0,1),flush=True)
    for k in steps:submit('0.0',k,z[k])
    for name,k,h in sweep(m,z,cases,steps,cap=n):
        assert error(h[:,0],z[k][:,0])<.001
        submit(name,k,h)
    assert np.isfinite(np.stack(a)).all()
if __name__=='__main__':t.set_num_threads(1);development()
