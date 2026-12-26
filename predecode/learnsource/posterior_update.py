"""One-pass conditional updates from all compatible segmentations, plus diagonal controls."""
from segment_model import *

def forward_backward(j):
    b,n,_=j.shape
    lj=j.log()
    left=[j.new_zeros(b)]
    right=[left[0]]
    for tick in range(1,n+1):
        left.append(logaddfluence(left,lj,tick))
        count=min(tick,L)
        tail=t.stack(right[-count:][::-1],-1)
        right.append((lj[:,n-tick,:count]+tail).logsumexp(-1))
    lf=t.stack(left,-1)
    lb=t.stack(right[::-1],-1)
    t.testing.assert_close(lf[:,-1],lb[:,0],rtol=0.,atol=1.e-9)
    return lf,lb

def moments(x,score,weight):
    v=x.reshape(-1,x.shape[-1])
    g=v.T@score.reshape(-1)
    h=v.T@(v*weight.reshape(-1,1))
    return g,h

@t.no_grad()
def statistics(b,policy,bg,hybrid):
    q,g,f=double_policy(policy)
    j,_=jumps(b,(q,g,f),bg,truncate=True)
    bsz,n=g.shape
    left,right=forward_backward(j)
    start=left[:,:-1]-right[:,:1]
    occupancy=(start+right[:,:-1]).exp()
    ratio=(start+right[:,1:]).exp()
    width=t.minimum(b['width'].long(),t.arange(n,0,-1)[None,:,None])
    ends=t.arange(n)[None,:,None]+width
    after=right.gather(1,ends.reshape(bsz,-1)).reshape_as(q)
    # The denominator of a compatible hidden action is the complete observed likelihood.
    ready=(b['lcp']>=width)&(width>0)
    long_ratio=(start[:,:,None]+after).masked_fill(~ready,-t.inf).exp()
    copy=q*g[:,:,None]
    short=copy*(1.-f)*(b['lcp']>0)*ratio[:,:,None]
    long=copy*f*long_ratio
    chosen=short+long
    transfer=chosen.sum(-1)
    native=(1.-g)*bg*ratio
    t.testing.assert_close(native+transfer,occupancy,rtol=0.,atol=1.e-9)
    assert float(occupancy.max())<=1.+1.e-9
    x=b['src'].double()
    u=b['query'].double()
    blocks={}
    gate_gradient,gate_curvature=moments(u,transfer-occupancy*g,occupancy*g*(1.-g))
    blocks['gate']=(gate_gradient,gate_curvature)
    qweight=transfer[:,:,None]*q
    score_gradient,second=moments(x,chosen-qweight,qweight)
    mu=(q.unsqueeze(-2)@x).squeeze(-2).reshape(-1,x.shape[-1])
    blocks['score']=(score_gradient,second-mu.T@(transfer.reshape(-1,1)*mu))
    if hybrid:
        visible=(width>1)
        blocks['choice']=moments(x,(long-chosen*f)*visible,chosen*f*(1.-f)*visible)
    return blocks,dict(loss=float(-right[:,0].mean()/n),copied=float(transfer.mean()),
                  occupancy=float(occupancy.mean()),span=float((long*(width>1)).sum()/bsz/n))

def derivative_check(b):
    reports=[]
    for mode in ('token','hybrid'):
        head=CacheMixture(mode).double()
        with t.no_grad():
            for parameter in head.parameters():parameter.add_(t.randn_like(parameter)*.2)
        policy=head(**visible_only(b))
        bg=b['temp'][:,:,2]
        blocks,values=statistics(b,policy,bg,mode=='hybrid')
        total=-train_nll(b,policy,bg).sum()*bg.shape[1]
        total.backward()
        assert abs(float(total.detach())/bg.numel()+values['loss'])<1.e-10
        for name,parameter in head.named_parameters():
            grad,hessian=blocks[name]
            err=float((grad-parameter.grad).abs().max())
            minimum=float(t.linalg.eigvalsh(hessian).min())
            assert err<1.e-8 and minimum>=-1.e-8,(mode,name,err,minimum)
            reports.append(dict(mode=mode,block=name,max_gradient_error=err,minimum_eigenvalue=minimum))
    write_json(SEG/'posterior-checks.json',reports)
    print('checked posterior derivatives for five parameter blocks',max(v['max_gradient_error'] for v in reports),flush=True)

@t.no_grad()
def estimate(train,bg,mode,budget,seed,n,steps,batchsize=16,diagonal=False):
    """The same minibatch order and exposure count as the gradient-based controls."""
    tic=time.monotonic()
    head=CacheMixture(mode)
    rng=np.random.default_rng(seed+46846)
    total=steps*batchsize
    order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(total/n))])[:total].reshape(-1,batchsize)
    accum={k:t.eye(v.numel(),dtype=t.double)*4. for k,v in head.named_parameters()}
    history=[]
    for j,ids in enumerate(order):
        batch=take(train,ids)
        policy=head(**visible_only(batch))
        values,row=statistics(batch,policy,bg[ids],mode=='hybrid')
        for key,parameter in head.named_parameters():
            grad,hessian=values[key]
            accum[key]+=hessian
            if diagonal:step=1.5*grad/accum[key].diag()
            else:step=1.5*t.linalg.solve(accum[key],grad)
            norm=float(step.norm())
            assert math.isfinite(norm)
            step*=min(1.,3./max(norm,1.e-14))
            parameter.add_(step.to(parameter.dtype))
            row[key]=norm
        history.append(row)
    report=dict(seed=seed,kind=mode,budget=budget,windows=n,steps=steps,batch=batchsize,order=rowhash(order),
                lr=1.5,history=history,parameters=sum(p.numel() for p in head.parameters()),sha=digest(head),
                weights={k:v.tolist() for k,v in head.state_dict().items()},seconds=time.monotonic()-tic,
                diagonal=diagonal,ridge=4.,clip=3.)
    print('posterior fit',mode,budget,'diagonal',diagonal,round(report['seconds'],2),
          round(history[-1]['loss'],5),peak(),flush=True)
    return head.eval(),report
