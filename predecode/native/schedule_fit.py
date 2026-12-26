"""Fit an input-independent causal schedule from one synthetic example, preserving all weights."""
from traverse import *
from scipy.optimize import minimize
import json
SCENES=('separate','shared','first','rest','second','token','turn','att-mlp','global')
def base_log(m,k,cut=3):
    assert 0<=cut<k and k<=m.L
    f=t.zeros((k,4,2),device=m.dev)
    f[cut:]=math.log((m.L-cut)/(k-cut))
    return f
def initial(m,k,cut,mode):
    f=base_log(m,k,cut)
    if mode in ('shared','first','rest','turn'):return f[:,:,:1].clone()
    if mode=='global':return f[:,0,0].clone().reshape(k,1,1)
    if mode=='att-mlp':return f[:,:2,:1].clone()
    if mode=='token':return f[:,:1].clone()
    if mode in ('separate','second'):return f
    raise KeyError(mode)
def log_table(m,value,cut,mode):
    k=len(value)
    if mode in ('shared','turn','global','token'):return value.expand(k,4,2)
    if mode=='att-mlp':return value.repeat(1,2,2)
    if mode=='first':return t.cat([value,base_log(m,k,cut)[:,:,1:]],2)
    if mode=='rest':return t.cat([base_log(m,k,cut)[:,:,:1],value],2)
    if mode in ('separate','second'):return value
    raise KeyError(mode)
def execute(m,inp,table,role=0):
    """input [batch,time,width], table [steps,2*layers,2], dim 2 selects singleton and other positions."""
    x=inp
    if role is None:role=0
    assert 0<=role<x.shape[1]
    sel=(t.arange(x.shape[1],device=x.device)!=role).long()
    factors=table[:,:,sel][...,None]
    for i in range(len(table)):
        for b in range(table.shape[1]):
            x=x+factors[i,b]*branch(m,x,b)
    return x
def synth(m,kind,T,seed=421,n=1):
    if kind=='one':return t.zeros((n,T),device=m.dev,dtype=t.long)
    if kind=='repeated':return ids(m,'noise',n,1,seed=seed).expand(n,T)
    return ids(m,kind,n,T,seed=seed)
def get_teacher(m,u):
    with t.no_grad():
        z,_=m.trajectory(u);x=z[0];gold=m.exit(z[-1])
        logits=m.unembed(gold).log_softmax(-1)
        return x,logits,logits.exp()
def objective(m,x,teacher,prob,table,role=0):
    out=m.exit(execute(m,x,table,role))
    logp=m.unembed(out).log_softmax(-1)
    loss=(prob*(teacher-logp)).sum(-1)
    return loss.mean()
def fit_case(m,k,u,mode='separate',cut=3,maxiter=32,penalty=.001,show=True,output=None):
    val=initial(m,k,cut,mode)
    role=1 if mode=='second' else 0
    x,lp,prob=get_teacher(m,u)
    time0=time.monotonic();log=[]
    def loss_grad(w):
        a=t.tensor(w.copy(),dtype=t.float32,device=m.dev,requires_grad=True)
        param=a.view_as(val)
        tab=log_table(m,param,cut,mode).exp()
        kl=objective(m,x,lp,prob,tab,role)
        loss=kl+penalty*(param-val).square().mean()
        grad=t.autograd.grad(loss,a)[0]
        num=float(loss.detach());g=grad.detach().cpu().double().numpy()
        assert np.isfinite(g).all() and np.isfinite(num)
        log.append([len(log),float(kl.detach()),num,float(np.linalg.norm(g)),time.monotonic()-time0])
        if show and (len(log)<=5 or len(log)%5==0):print('schedule',mode,k,len(log),np.round(log[-1][1:],7),flush=True)
        return num,g
    start=val.cpu().numpy().astype('d').ravel()
    result=minimize(loss_grad,start,jac=True,method='L-BFGS-B',bounds=[(math.log(.35),math.log(4.))]*len(start),
                    options=dict(maxiter=maxiter,maxls=15,ftol=1.e-9,gtol=1.e-6))
    v=t.tensor(result.x,dtype=t.float32,device=m.dev).view_as(val)
    tab=log_table(m,v,cut,mode).exp()
    print('summary',mode,k,len(start),len(log),result.status,result.nit,result.fun,round(time.monotonic()-time0,2),flush=True)
    if output is not None:
        np.savez_compressed(output,inputs=u.cpu().numpy(),mode=mode,cut=cut,k=k,role=role,initial=start,history=np.array(log),
                best=result.x,table=tab.cpu().numpy(),niter=result.nit,status=result.status,objective=result.fun)
    return tab
@t.no_grad()
def score(m,k,u,methods,cut=3):
    z,_=m.trajectory(u);gold=m.exit(z[-1])
    out={'full':gold,'raw':m.exit(z[k]),'analytical':m.exit(execute(m,z[0],base_log(m,k,cut).exp()))}
    for key,table in methods.items():
        out[key]=m.exit(execute(m,z[0],table,1 if key.endswith('second') else 0))
    return matrix(m,gold,out,u)
def pilot(base='reports/native/schedule',tcal=24,teval=48,k=8,maxiter=32,mode='separate',kind='noise',dev='cpu'):
    base=Path(base);base.mkdir(exist_ok=True,parents=True)
    m=model('llama',dev)
    key=f'{k}-{kind}-{mode}-{tcal}'
    u=synth(m,kind,tcal)
    v=ids(m,'validation',1,teval)
    with t.no_grad():
        z,_=m.trajectory(u,k)
        new=execute(m,z[0],t.ones((k,4,2),device=m.dev))
        assert t.equal(z[-1],new),(z[-1]-new).abs().max()
    tab=fit_case(m,k,u,mode,maxiter=maxiter,output=base/(key+'.npz'))
    print(tab.cpu().numpy().round(4),flush=True)
    vals=score(m,k,v,{mode:tab})
    np.savez_compressed(base/(key+'-eval.npz'),**vals)
    for name,r in vals.items():print(name,r.astype('d').mean((0,1)),flush=True)
if __name__=='__main__':
    t.set_num_threads(1);pilot()
