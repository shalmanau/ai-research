"""Frozen first-position advance, then a short history of reweighted residual increments.
Weights C are fitted only to outputs on synthetic IDs or the named calibration set.
"""
from schedule_fit import *
from rates import addend
from scheduler_controls import early
from timegrid import readout
def segments(k,order):
    assert 1<=order<=k
    return [min(order,i+1) for i in range(k)]
def convert(w,k,order):
    # w shape [nBranches, number of trainable weights for one branch].
    lens=segments(k,order);m=w.shape[0]
    assert w.ndim==2 and w.shape[1]==sum(lens)
    rows=[]
    for i,chunk in enumerate(t.split(w,lens,dim=1)):
        lo=i+1-lens[i]
        rows.append(F.pad(chunk,(lo,k-i-1)))
    return t.stack(rows)
def execute_history(m,x,C,jump=True,keep_first=True,order=None):
    k=len(C);NB=2*m.core;order=order or k
    assert C.shape==(k,NB,k)
    if jump:
        p=x[:,:1]
        for i in range(m.L-k):p=m.step(p,None,i)
        x=t.cat((p,x[:,1:]),dim=1)
    prev=[[] for _ in range(NB)]
    for i in range(k):
        n=min(i+1,order)
        for b in range(NB):
            u=addend(m,x,b)
            regular=u[:,1:] if keep_first else u
            buf=prev[b];buf.append(regular)
            if len(buf)>n:del buf[0]
            vals=t.stack(buf,0)
            corr=t.mv(vals.flatten(1).T,C[i,b,i+1-n:i+1]).reshape_as(regular)
            y=x+u
            x=t.cat([y[:,:1],y[:,1:]+corr],1) if keep_first else y+corr
    return x
def solve(m,u,k=8,order=8,jump=True,keep=True,maxiter=32,penalty=.001,show=True,output=None,teacher=None):
    if teacher is None:x,lp,p=get_teacher(m,u)
    else:x,lp,p=teacher
    shape=(2*m.core,sum(segments(k,order)))
    log=[];start=time.monotonic()
    def f(w):
        a=t.tensor(w.copy(),dtype=t.float32,device=m.dev,requires_grad=True)
        C=convert(a.view(*shape),k,order)
        h=execute_history(m,x,C,jump,keep,order)
        q=m.unembed(m.exit(h)).log_softmax(-1)
        kl=(p*(lp-q)).sum(-1).mean()
        error=kl+penalty*a.square().mean()
        grad=t.autograd.grad(error,a)[0].cpu().double().numpy()
        v=float(error.detach());assert np.isfinite(grad).all() and np.isfinite(v)
        log.append([len(log),float(kl.detach()),v,float(np.linalg.norm(grad)),time.monotonic()-start])
        if show and (len(log)<=4 or len(log)%5==0):print('coeff',k,order,len(log),np.round(log[-1][1:],6),flush=True)
        return v,grad
    init=np.zeros(np.prod(shape))
    opt=minimize(f,init,jac=True,method='L-BFGS-B',bounds=[(-.9,1.5)]*len(init),
            options=dict(maxiter=maxiter,maxls=15,ftol=1.e-9,gtol=1.e-6))
    v=t.tensor(opt.x,dtype=t.float32,device=m.dev).view(*shape)
    C=convert(v,k,order)
    print('solved',m.tag,k,order,jump,keep,len(init),len(log),opt.status,opt.nit,opt.fun,round(time.monotonic()-start,1),flush=True)
    if output:
        np.savez_compressed(output,inputs=u.cpu().numpy(),k=k,order=order,jump=jump,keep=keep,history=np.array(log),
            table=C.cpu().numpy(),niter=opt.nit,status=opt.status,objective=opt.fun,penalty=penalty)
    return C
@t.no_grad()
def pilot_score(m,u,C,root):
    k=len(C);z,_=m.trajectory(u);truth=m.exit(z[-1])
    baselines={'full':z[-1],'early':z[k],'leading':early(m,z[0],k)}
    baselines['history']=execute_history(m,z[0],C)
    baselines['no-advance']=execute_history(m,z[0],C,False)
    baselines['no-fix']=execute_history(m,z[0],C,True,False)
    fixed='reports/native/schedule/8-noise-separate-24.npz'
    if k==8:
        baselines['AF']=execute(m,z[0],t.as_tensor(np.load(fixed)['table'],device=m.dev))
        baselines['AB']=execute(m,z[0],base_log(m,k,3).exp())
    assert t.allclose(execute_history(m,z[0],t.zeros_like(C)),baselines['leading'],atol=1.e-6)
    assert t.allclose(baselines['leading'][:,0],baselines['history'][:,0],rtol=1.e-4,atol=.01)
    bank=t.stack([m.exit(y) for y in baselines.values()])
    a=readout(m,truth,u,bank)
    for name,row in zip(baselines,a):print(name,np.round(row.mean((0,1),dtype='d'),6),flush=True)
    np.savez_compressed(root/'pilot.npz',stats=a,names=np.array(list(baselines)))
def pilot():
    t.set_num_threads(1);m=model('llama','cpu')
    root=Path('reports/native/history');root.mkdir(exist_ok=True,parents=True)
    u=synth(m,'noise',24)
    file=root/'8-8-noise-24.npz'
    if file.exists():C=t.as_tensor(np.load(file)['table'])
    else:C=solve(m,u,output=file)
    pilot_score(m,ids(m,'validation',1,48),C,root)
if __name__=='__main__':pilot()
