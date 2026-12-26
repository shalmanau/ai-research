"""One-position scale intervention. All proxy metrics exclude both manipulated locations."""
from clockwork import *
def fromtrace(key,T,rows):
    z,_=load('llama',key,2,128,10)
    return [v[:rows,:T].clone() for v in z]
def change(x,donor,kind,idx=0):
    y=x.clone();v=x[:,idx];w=donor
    norm=lambda z:mag(z)[:,None].clamp(min=1e-10)
    if kind=='state':val=w
    elif kind=='scale':val=v*(norm(w)/norm(v))
    elif kind=='rotate':val=w*(norm(v)/norm(w))
    elif isinstance(kind,(float,int)):val=v*kind
    else:raise KeyError(kind)
    y[:,idx]=val
    return y
def error(x,y,eps=1.e-10):return (x-y).norm()/y.norm().clamp(min=eps)
def measure(m,h,z,offset=4):
    # Exclude first four positions and never include the final position, which has no following label.
    main=slice(offset,-1)
    g=m.exit(h[:,main]);ref=t.stack([m.exit(y[:,main]) for y in z[1:]])
    sim=F.cosine_similarity(g[None],ref,-1).mean((1,2))
    dev=(ref-g).flatten(1).norm(dim=1)/ref.flatten(1).norm(dim=1).clamp(min=1e-9)
    return dict(pos0=float(mag(h[:,0]).mean()),pos1=float(mag(h[:,1]).mean()),
            others=float(mag(h[:,main]).mean()),cos10=float(sim[-1]),rel10=float(dev[-1]),
            closest=int(sim.argmax())+1,**{'cos'+str(i+1):float(v) for i,v in enumerate(sim[:-1])})
@t.inference_mode()
def pilot(first=5,rows=1,T=48,dev='cpu',dest='reports/native/sinkpilot'):
    m=model('llama',dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m.head=None;del m.w['lm_head.weight']
    z=[v.to(dev) for v in fromtrace('validation',T,rows)]
    other=[v.to(dev) for v in fromtrace('noise',T,rows)]
    variants=[('scale2',change(z[first],z[first+2][:,0],'scale')),('state2',change(z[first],z[first+2][:,0],'state')),
        ('rotate2',change(z[first],z[first+2][:,0],'rotate')),('scale1',change(z[first],z[first+1][:,0],'scale')),
        ('scale-1',change(z[first],z[first-1][:,0],'scale')),('foreign2',change(z[first],other[first+2][:,0],'state')),
        ('second',change(z[first],z[first+2][:,0],.5,1)),('native',z[first])]
    x=t.cat([q[1] for q in variants]);table=[];tic=time.monotonic()
    pool=[]
    for step in range(first,13):
        if step!=first:x=m.step(x,None,step-1)
        res=[]
        for (name,_),h in zip(variants,x.split(rows)):
            r=dict(name=name,step=step,**measure(m,h,z))
            table.append(r)
            res.append((name,r['closest'],round(r['cos10'],4),round(r['pos0']/1000,1)))
            if name=='native' and step<=10:
                dd=error(h,z[step]).item()
                assert dd<1e-3,(step,dd)
        pool.append(x.cpu().clone());record(dest,table)
        print(step,round(time.monotonic()-tic,1),res,flush=True)
    np.savez(dest/'states.npz',states=t.stack(pool).numpy(),variants=[q[0] for q in variants])
if __name__=='__main__':t.set_num_threads(1);pilot()
