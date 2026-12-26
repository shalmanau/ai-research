"""Can we advance the internal iteration index of an already trained decoder?"""
from clockwork import *
from sinkphase import fromtrace
def normed(x):return x/mag(x)[...,None].clamp(min=1e-10)
def bridge(train,target,i,j,mode='bias',first='fixed'):
    # Calibration is a separate sequence. No state of the target beyond i may be accessed.
    assert len(target)==i+1 and j>i
    x=target[i];m=lambda a:a[:,4:].mean((0,1))
    u=m(train[i]);v=m(train[j]);c=v-u
    if mode=='bias':h=x+c
    elif mode=='negative':h=x-c
    elif mode=='shuffled':h=x+c.roll(29,0)
    elif mode=='same':h=x
    elif mode=='direction':h=mag(x)[...,None]*normed(x+c)
    elif mode=='length':h=mag(x+c)[...,None]*normed(x)
    elif mode.startswith('top'):
        k=int(mode[3:])
        w=t.zeros_like(c);ix=c.abs().topk(k).indices;w[ix]=c[ix];h=x+w
    elif mode=='variance':
        z=train[i][:,4:]-u;y=train[j][:,4:]-v
        h=(x-u)*(y.norm()/z.norm())+v
    elif mode=='channels':
        z=train[i][:,4:]-u;y=train[j][:,4:]-v
        h=(x-u)*(y.norm(dim=(0,1))/z.norm(dim=(0,1)).clamp(min=1e-7))+v
    elif mode=='ridge':
        z=(train[i][:,4:]-u).flatten(0,1)
        y=(train[j][:,4:]-v).flatten(0,1)
        K=z@z.T;K.diagonal().add_(.05*K.diagonal().mean())
        h=x+c+((x-u)@z.T)@t.linalg.solve(K,y-z)
    elif mode.startswith('cd'):
        a=float(mode[2:]);h=x+a*(x-target[1])
    elif mode=='repeat':h=x+(x-target[i-1])*(j-i)
    elif mode in ('linear','linear-g','vel','vel-g','affine','affine-g','path','path-g'):
        z=[v[:,4:] for v in train[:j+1]]
        kind={'linear':'diag','vel':'last','affine':'last2','path':'path'}[mode.split('-')[0]]
        w=fit(z,z[0],i,kind,alpha=.03,shared=mode.endswith('-g'))
        h=update(target,target[0],i,kind,w)
    else:raise KeyError(mode)
    if first=='fixed':
        # The same foreign token vector is written to position zero of every sequence.
        h=h.clone();h[:,0]=train[j][0,0]
    elif first=='untouched':
        h=h.clone();h[:,0]=x[:,0]
    elif first=='common':pass
    else:raise KeyError(first)
    return h
def shrink(m):
    m.head=None
    for name in list(m.w):
        if name in ('lm_head.weight','output.output.weight'):del m.w[name]
    return m
def futures(m,X,anchor,start,end,bs):
    h=X
    for i in range(start,end):
        h=t.cat([m.step(u,p,i) for u,p in zip(h.split(bs),anchor.split(bs))])
    return h
def screen(m,training,z,p,k,i,recipes,bs=8):
    goal=m.exit(z[-1])
    j=m.L-k+i
    n=len(p)
    assert i>=0 and 0<k<m.L and i<=k
    r=[bridge(training,z[:i+1],i,j,mode,first) for mode,first in recipes]
    X=t.cat(r)
    lead=p.repeat(len(r),1,1)
    Y=futures(m,X,lead,j,m.L,bs)
    for (mode,first),h in zip(recipes,Y.split(n)):
        name=f'{k}-{i}-{mode}-{first}'
        result=m.exit(h)
        q=result[:,4:-1];g=goal[:,4:-1]
        sim=F.cosine_similarity(q,g,-1).mean().item()
        raw=(q-g).norm()/g.norm()
        q0=q-q.mean((0,1));g0=g-g.mean((0,1))
        sim0=F.cosine_similarity(q0,g0,-1).mean().item()
        a=dict(name=name,k=k,i=i,j=j,mode=mode,first=first,cos=sim,relative=raw.item(),centered=sim0)
        yield a,h
@t.inference_mode()
def pilot(T=48,rows=1):
    m=shrink(model('llama','cpu'));z=fromtrace('validation',T,rows)
    train=fromtrace('train',128,2);dest=Path('reports/native/vdev');dest.mkdir(exist_ok=True,parents=True)
    stats=[];tic=time.monotonic()
    known={}
    for k in (5,7,8):
        for i in ([5,4,3,2,1] if k==5 else [k,k-1,k-2]):
            modes=['bias','same','variance','affine-g','affine','vel','linear','path']
            if i>=k-1:modes+=['top8','top64','channels','ridge','direction','length','negative','cd0.75','repeat']
            recipes=[(key,'fixed') for key in modes]+[(key,'common') for key in ['bias','same','affine-g']]
            res=[]
            for row,h in screen(m,train,z,z[0],k,i,recipes):
                stats.append(row);known[row['name']]=h.numpy()
                res.append((row['mode']+'-'+row['first'][0],round(row['cos'],4),round(row['centered'],4)))
            print(k,i,sorted(res,key=lambda r:-r[-1])[:5],round(time.monotonic()-tic,1),flush=True)
            record(dest,stats)
            np.savez(BASE/'jump-llama.npz',**known)
if __name__=='__main__':t.set_num_threads(1);pilot()
