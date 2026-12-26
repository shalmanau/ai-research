"""Portable NumPy implementation for larger held-out problems, with no accelerator dependence."""
import numpy as np
from scipy.special import expit,ndtri
from scipy.stats import rankdata
def cent(x):
    y=x-x.mean(-1,keepdims=True)
    return y-y.mean(-2,keepdims=True)
def std(x):
    x=cent(x);return x/np.sqrt(np.mean(x*x).clip(min=1e-14))
def cal(x):
    x=cent(x)
    v=x*x
    return x/(v.mean(-1,keepdims=True)*v.mean(-2,keepdims=True)).clip(min=1.e-24)**.25
def gu(x):
    return ndtri(((rankdata(x,axis=0)-.5)/len(x)).clip(.0001,.9999)).astype('f')
def normx(x):
    return x/np.sqrt((x*x).sum(-1,keepdims=True)).clip(min=1.e-12)
def prepare(x,length):
    n=len(x);idx=[0,1,2,4,8,16,n//8,n//4]
    def desc(h):
        y=np.sort(h,axis=-1)[:,::-1]
        return np.column_stack((y[:,idx],y.mean(1),y.std(1,ddof=1),y[:,:5].mean(1),np.diag(h)))
    raw=cent(x);np.fill_diagonal(raw,0)
    a=normx(raw)
    aa=a@a
    d=gu(np.column_stack((length,desc(x),desc(aa),desc(aa@a))))
    near=a*(a>=np.partition(a,-12,axis=-1)[:,[-12]])
    v=[d[:,1:13],d[:,13:],gu(near@d),d]
    ed=[normx(np.sign(raw)*abs(raw)**p) for p in (.75,1.35,.48)]
    b=normx(raw.clip(min=0))
    c=b@b;np.fill_diagonal(c,0)
    ed.append(normx(b-(c*b).sum(-1,keepdims=True)/(c*c).sum(-1,keepdims=True).clip(min=1.e-7)*c))
    return v,ed
def prior(a,b):
    s,r=a[-1][:,:1],b[-1][:,:1].T
    z=[s*r,abs(s-r),abs((s+r)*.5)]
    for x,y in zip(a,b):
        z.extend([std(x@y.T),std(normx(x)@normx(y).T),abs((x*x).mean(1,keepdims=True)-(y*y).mean(1))])
    return np.stack(z,-1).clip(-6,6)
def balance(x):
    p=np.exp((x-x.max(1,keepdims=True)).clip(-38,0))
    for _ in range(6):
        p/=p.sum(0,keepdims=True);p/=p.sum(1,keepdims=True)
    return p
def ff(x,state,k,start=0):
    for j in range(start,5,2):
        x=x@state[k+'.'+str(j)+'.weight'].T+state[k+'.'+str(j)+'.bias']
        if j<4:x*=expit(x)
    return x[:,:,0]
def run(state,g,h,l,r,it=15):
    x,A=prepare(g,l);y,B=prepare(h,r)
    z=prior(x,y)
    t,u,v,w=state['temp']
    s=cent(ff(z,state,'seed')+t*(.45*z[:,:,0]+.5*z[:,:,4]+.3*z[:,:,10]+.5*z[:,:,13]))
    p=balance(s);prev=np.zeros_like(p)
    yield p
    const=z@state['update.0.weight'][:,:15].T+state['update.0.bias']
    rest=state['update.0.weight'][:,15:].T
    for _ in range(it):
        m=[a@p@b.T for a,b in zip(A,B)]
        a=[cal(c) for c in m];b=[std(c) for c in m]
        q=s*p
        st=[s,prev,np.sqrt(p),.5*(p.max(1,keepdims=True)+p.max(0,keepdims=True)),p*len(p)**.5,q.sum(1,keepdims=True)+q.sum(0,keepdims=True)]
        raw=np.stack(st+a+b,-1).clip(-8,8)@rest+const
        raw*=expit(raw)
        out=ff(raw,state,'update',2)+u*s+v*a[0]+w*prev
        prev=a[0]
        p=balance(out)
        yield p
