"""Find causal first-slot signals by integrating the full teacher KL on noise.

The pre-registered input is a single sequence of random tokens. No evaluation
text, model weights, or labels are supplied to the inference-time controller.
"""
from messages import *
from codebook import write
from schedule_fit import synth
import json,csv
def direction(bank,k=8,start=3):
    assert start>=3 and k<=10
    return (bank[10-k+start-3:]-bank[start-3:k-3]).reshape(k-start,2,2,3,128)
def setup(m,u,k=8):
    z,_=m.trajectory(u,10)
    p,_=signal(m,z[0][:,0],10)
    p=p[:,:k*2]
    return z,p
def render(m,states,msg,delta,k=8,start=3):
    # delta has one axis for experiments. Batch across variants, then across passages.
    n=len(msg);ch=len(delta)
    assert delta.shape[1:]==(k-start,2,2,3,128)
    early=msg[:,:start*2].repeat(ch,1,1,1)
    patch=msg[None,:,start*2:]+delta.reshape(ch,1,(k-start)*2,2,384)
    out=t.cat([early,patch.flatten(0,1)],1)
    h=states[start].repeat(ch,1,1)
    for i in range(start,k):
        h=replay(m,h,out,i)
    return h.view(ch,n,*h.shape[1:])
def integrate(m,u,bank,k=8,degree=12,offset=4,start=3):
    with t.no_grad():
        z,msg=setup(m,u,k)
        teacher=m.unembed(m.exit(z[-1][:,offset:])).log_softmax(-1)
        p=teacher.exp()
        D=direction(bank,k,start)
    def kl(a):
        y=render(m,z,msg,a[None],k,start)[0]
        q=m.unembed(m.exit(y[:,offset:])).log_softmax(-1)
        return (p*(teacher-q)).sum(-1).mean()
    with t.no_grad():
        initial=float(kl(t.zeros_like(D)));final=float(kl(D))
    goal=initial-final
    T=time.monotonic()
    for _ in range(5):
        val=t.zeros_like(D,dtype=t.float64)
        points,weights=np.polynomial.legendre.leggauss(degree)
        history=[]
        for j,(a,w) in enumerate(zip((points+1.)/2,weights/2)):
            x=(D*a).detach().requires_grad_()
            L=kl(x)
            h=t.autograd.grad(L,x)[0]
            val.add_(-w*h.double()*D.double())
            history.append((a,w,float(L.detach()),-float((h*D).sum())))
            print('node',degree,j,np.round(history[-1],5),round(time.monotonic()-T,1),flush=True)
        measured=val.sum().item()
        err=abs(measured-goal)/max(1e-8,abs(goal))
        print('integral',initial,final,goal,measured,err,flush=True)
        if err<.01:return dict(u=u.cpu().numpy(),k=k,start=start,offset=offset,base=initial,full=final,target=goal,
                           fraction_err=err,samples=np.array(history),integrated=val.cpu().numpy(),change=D.cpu().numpy())
        degree*=2
    raise ArithmeticError('quadrature has not converged')
def ranking(val,start):
    score=val.sum(-1)
    order=np.unravel_index(np.argsort(-score.ravel(),kind='stable'),score.shape)
    rows=[]
    for rank,(q,b,g,h) in enumerate(zip(*order)):
        x=val[q,b,g,h]
        rows.append(dict(rank=rank+1,step=start+q+1,block=b,kind='kv'[g],head=h,score=x.sum(),share=x.sum()/score.sum(),
                    positive=x[x>0].sum(),negative=x[x<0].sum()))
    return rows
def masks(val):
    score=val.sum(-1)
    order=np.argsort(np.argsort(-score.ravel(),kind='stable')).reshape(score.shape)
    yield 'raw',np.zeros(score.shape)
    yield 'all',np.ones(score.shape)
    for j in [1,2,4,8,12,16,24,32]:
        yield f'first-{j}',(order<j).astype('f')
    for axis,keys in enumerate([[f't{j}' for j in range(len(score))],['a','b'],['k','v'],['g0','g1','g2']]):
        for i,key in enumerate(keys):
            yield key,(np.indices(score.shape)[axis]==i).astype('f')
    for j in [1,2,4,8]:
        yield f'skip-{j}',(order>=j).astype('f')
        yield f'invert-{j}',-(order<j).astype('f')
    for a in range(2):
        for b in range(2):
            for h in range(3):
                x=np.zeros_like(score);x[:,a,b,h]=1
                yield f'path-{a}-{"kv"[b]}-{h}',x
@t.no_grad()
def basic(m,res,dest,split='validation',n=1,T=48,bsize=4,short=False):
    k=int(res['k']);start=int(res['start'])
    u=ids(m,split,n,T)
    z,msg=setup(m,u,k)
    D=t.tensor(res['change'],device=m.dev)
    methods=list(masks(res['integrated']))
    if short:methods=[x for x in methods if x[0] in ('raw','all','first-1','first-2','first-4','first-8','k','v','skip-4','invert-4')]
    rec=Recorder(m,u,m.exit(z[10]),dest,split,time.monotonic())
    rec.add(z[10],'reference','native',10,-1);rec.add(z[k],'reference','native',k,-1)
    for j in range(0,len(methods),bsize):
        group=methods[j:j+bsize]
        W=t.tensor(np.stack([v for _,v in group]),dtype=D.dtype,device=m.dev)
        out=render(m,z,msg,W[...,None]*D,k,start)
        for (case,_),h in zip(group,out):
            if case=='raw':assert error(h[:,1:],z[k][:,1:]).item()<.0005
            rec.add(h,'switch',case,k,start)
    rec.flush()
    return rec.rows
def run(dest='reports/native/switch',dev='cpu',k=8):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    t.set_num_threads(1)
    m=model('llama',dev)
    with t.no_grad():
        bank,_=templates(m)
        ref=np.load('reports/native/code/profiles.npz')['balanced-7'].reshape(7,1536)
        np.testing.assert_allclose(bank.cpu().numpy(),ref,rtol=3e-4,atol=.0002)
    u=synth(m,'noise',24)
    assert np.array_equal(u.cpu().numpy(),np.load('reports/native/schedule/8-noise-separate-24.npz')['inputs'])
    file=dest/f'noise-{k}.npz'
    if file.exists():res=dict(np.load(file))
    else:
        res=integrate(m,u,bank,k)
        np.savez_compressed(file,**res)
    rows=ranking(res['integrated'],int(res['start']))
    write(dest/f'ranking-{k}.csv',rows)
    for row in rows[:8]:print('top',row,flush=True)
    comparison=basic(m,res,dest/f'pilot-{k}',short=True)
    for r in comparison:print('val',r['treatment'],r['agree'],r['nll'],r['kl'],flush=True)
if __name__=='__main__':run()
