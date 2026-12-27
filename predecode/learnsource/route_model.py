"""One-pass generalized EM steps for small, causal mixtures of five distributions."""
from route_data import *

ARMS={'post':None,'static':None,'no-history':None,'adam035':.035,'adam100':.10,
      'adam250':.25,'nonlinear':.035}
SOURCES=len(INPUTS)
BATCH_N=16

def size(arm):
    if arm=='no-history':return len(FIELDS)
    if arm=='static':return 1
    return len(HISTORY)+len(FIELDS)

class Mixer(nn.Module):
    def __init__(self,arm,seed):
        super().__init__()
        self.width=size(arm)
        self.w=nn.Parameter(t.zeros((SOURCES,self.width),dtype=t.float64))
        self.extra=None
        if arm=='nonlinear':
            t.manual_seed(seed+7)
            self.extra=nn.Sequential(nn.Linear(self.width,16),nn.SiLU(),nn.Linear(16,SOURCES)).double()
            nn.init.zeros_(self.extra[-1].weight);nn.init.zeros_(self.extra[-1].bias)
    def forward(self,x):
        x=x[...,:self.width]
        raw=x@self.w.T
        if self.extra is not None:raw=raw+self.extra(x)
        return raw.softmax(-1)

def moments(x,s,z):
    n,d=x.shape
    g=(z-s).T@x
    projected=(s[:,:,None]*x[:,None,:]).reshape(n,-1)
    h=-(projected.T@projected)
    for k in range(s.shape[1]):
        block=slice(k*d,(k+1)*d)
        h[block,block]+=x.T@(s[:,k,None]*x)
    return g.reshape(-1),h

def train(seed,arm,batch):
    n=len(batch['x'])
    net=Mixer(arm,seed)
    data=batch['x'][:,:,:net.width]
    model_seed=seed+46846
    order=np.random.default_rng(model_seed).permutation(n).reshape(-1,BATCH_N)
    lr=ARMS[arm]
    tic=time.monotonic();cpu=time.process_time()
    if lr is None:precision=4.*t.eye(net.w.numel(),dtype=t.double)
    else:opt=t.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    log=[]
    for idx in order:
        x=data[idx].reshape(-1,net.width)
        v=batch['v'][idx].reshape(-1,SOURCES)
        if lr is None:
            with t.no_grad():
                s=net(x)
                a=s*v
                norm=a.sum(-1,keepdim=True)
                z=a/norm
                g,h=moments(x,s,z)
                precision+=h
                move=1.5*t.linalg.solve(precision,g)
                magnitude=float(move.norm())
                assert math.isfinite(magnitude)
                net.w.add_(move.reshape_as(net.w),alpha=min(1.,3./max(magnitude,1.e-14)))
                loss=-norm.log().mean()
        else:
            opt.zero_grad(set_to_none=True)
            loss=-(net(x)*v).sum(-1).log().mean()
            loss.backward()
            magnitude=float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            opt.step()
        log.append([float(loss.detach()),magnitude])
    rec=dict(seed=seed,arm=arm,n=n,steps=len(log),lr=lr,seconds=time.monotonic()-tic,
          cpu=time.process_time()-cpu,sha=digest(net),order=rowhash(order),parameters=sum(p.numel() for p in net.parameters()),
          weights={k:v.tolist() for k,v in net.state_dict().items()},history=log)
    return net.eval(),rec

@t.inference_mode()
def score(net,b):
    s=net(b['x'])
    values=b['v']
    p=values[:,:,0]
    q=(s*values).sum(-1)
    assert (q>0.).all() and (q<=1.+1.e-10).all()
    initial=F.pad((p.log()-DELTA).cumsum(1),(1,0))
    active=F.pad(q.log().cumsum(1),(1,0))
    ratio=(initial[:,:-1]-active[:,:-1]).logcumsumexp(1)+math.log(-math.expm1(-DELTA))
    safe=t.logaddexp(initial,active+F.pad(ratio,(1,0),value=-t.inf))[:,1:]
    prefix=((initial[:,1:]-safe)/t.arange(1,T+1)).amax(1)+DELTA
    assert prefix.max()<=DELTA+1.e-10 and (safe.diff(dim=1)<=1.e-10).all()
    return dict(plain=(-active[:,-1]/T).numpy(),safe=(-safe[:,-1]/T).numpy(),
        worst=prefix.numpy(),mixture=s.mean(1).numpy())

def synthetic():
    t.manual_seed(2638)
    n=21;vocab=13
    x=t.randn((n,4),dtype=t.float64)
    w=t.randn((SOURCES,4),dtype=t.float64,requires_grad=True)*.2
    table=t.randn(n,SOURCES,vocab,dtype=t.float64).softmax(-1)
    y=t.randint(0,vocab,(n,))
    v=table[t.arange(n),:,y]
    s=(x@w.T).softmax(-1)
    a=s*v;prob=a.sum(-1,keepdim=True)
    z=(a/prob).detach()
    g,h=moments(x,s.detach(),z)
    true=t.autograd.grad(prob.log().sum(),w)[0]
    surrogate=lambda w:-((x@w.T).log_softmax(-1)*z).sum()
    ref=t.autograd.functional.hessian(surrogate,w).reshape_as(h)
    e1=float((g-true.reshape(-1)).abs().max())
    e2=float((h-ref).abs().max())
    assert e1<1.e-11 and e2<1.e-11
    # Compare every projected prefix against direct Bayesian filtering.
    weights=t.randn((3,T,SOURCES),dtype=t.double).softmax(-1)
    allprobs=t.randn((3,T,SOURCES,vocab),dtype=t.double).softmax(-1)
    targets=t.randint(0,vocab,(3,T))
    details=allprobs.gather(-1,targets[:,:,None,None].expand(-1,-1,SOURCES,1)).squeeze(-1)
    out=score(lambda a:a,dict(x=weights,v=details))
    old=t.ones(3,dtype=t.double)
    total=t.zeros_like(old)
    for i in range(T):
        base=allprobs[:,i,0]
        routed=(weights[:,i,:,None]*allprobs[:,i]).sum(1)
        preserved=old[:,None]*math.exp(-DELTA)
        pred=preserved*base+(1.-preserved)*routed
        assert (pred.sum(1)-1.).abs().max()<1.e-11
        obs=targets[:,i];idx=t.arange(3)
        score_value=pred[idx,obs]
        total+=score_value.log()
        old=preserved[:,0]*base[idx,obs]/score_value
    e3=float(np.abs(total.numpy()/T+out['safe']).max())
    assert e3<1.e-11
    return dict(max_gradient=e1,max_curvature=e2,max_safe=e3)

if __name__=='__main__':
    check=dict(**synthetic(),**verify_data())
    write_json(ROUTE/'checks.json',check)
    print('independent checks',check,flush=True)
