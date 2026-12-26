"""Estimate how much of a missing recurrent trajectory is predictable at low cost."""
from stories import *
from dataclasses import dataclass
import csv
def sync(m):
    if 'cuda' in str(m.dev):t.cuda.synchronize(m.dev)
def model(tag,*args):
    if tag=='stories':return Stories(*args)
    if tag=='llama':
        from llama import Llama
        return Llama(*args)
    if tag.startswith('ifm'):
        from huginn import Huginn
        return Huginn(*args,tag=tag)
    raise ValueError(tag)
def ids(m,name,n,T,offset=0,seed=421):
    u=tokens(m,name,n,T,offset,seed)
    print(m.tag,name,n,T,hashlib.sha256(u.tobytes()).hexdigest(),flush=True)
    return t.as_tensor(u,device=m.dev)
def trace(m,u,bs=8,K=None):
    arrays=[m.trajectory(r,K) for r in u.split(bs)]
    return [t.cat(v) for v in zip(*(z[0] for z in arrays))],t.cat([r[1] for r in arrays])
def dot(x,y):return (x*y).sum(-1)
def mag(x):return x.square().sum(-1).sqrt()
def features(z,p,k,kind):
    if kind=='diag':return [z[k]]
    if kind=='last':return [z[k]-z[k-1]]
    if kind=='last2':return [z[k],z[k]-z[k-1]]
    if kind=='inject':return [z[k],z[k]-z[k-1],p]
    if kind=='path':return [z[0]]+[v-u for u,v in zip(z,z[1:k+1])]
    if kind=='all':return [p,z[0]]+[v-u for u,v in zip(z,z[1:k+1])]
    raise KeyError(kind)
def fit(z,p,k,kind,alpha=.03,shared=False):
    """Regression δ_c = b_c + sum_i W_ic x_ic with optional sharing of W_ic over c."""
    y=(z[-1]-z[k]).flatten(0,1)
    x=t.stack([v.flatten(0,1) for v in features(z,p,k,kind)],-1)
    mu=x.mean(0);c=y.mean(0)
    x=x-mu;y=y-c
    f=x.shape[-1]
    if shared:
        a=x.reshape(1,-1,f);b=y.reshape(1,-1,1)
    else:
        a=x.transpose(0,1);b=y.T.unsqueeze(-1)
    gram=a.transpose(1,2)@a
    G=gram.diagonal(dim1=-2,dim2=-1).clamp(min=1e-10)
    r=t.diag_embed(G*alpha)
    W=t.linalg.solve(gram+r,a.transpose(1,2)@b)[:,:,0]
    offset=c-(W*mu).sum(-1)
    return W,offset
def update(z,p,k,kind,rule):
    W,c=rule
    x=z[k]+c
    for j,w in zip(features(z,p,k,kind),W.T):x=x+j*w
    return x
def estimators(m,cal,target,k,methods):
    train,p=cal;x,a=target
    y=x[k];D=m.L-k
    bias=(train[-1]-train[k]).mean((0,1))
    for op in methods:
        if op=='raw':h=y
        elif op=='offset':h=y+bias
        elif op=='wrong':h=y+bias.roll(17)
        elif op=='repeat':h=y+(y-x[k-1])*D
        elif op=='code':h=y+m.hint[k:m.L].sum(0)
        elif op=='anchor':h=y+a*D
        elif op=='known':h=y+a*D+m.hint[k:m.L].sum(0)
        elif op=='codefit':
            rem=bias-D*p.mean((0,1))
            h=y+a*D+rem
        else:
            shared=op.startswith('global-')
            kind=op.removeprefix('global-')
            h=update(x,a,k,kind,fit(train,p,k,kind,shared=shared))
        yield op,h
def evaluate(m,h,truth,gold,chunk=128):
    y=truth[:,1:].reshape(-1)
    f=h[:,:-1].flatten(0,1);g=gold[:,:-1].flatten(0,1)
    vals=[]
    for i in range(0,len(y),chunk):
        p=m.unembed(f[i:i+chunk])
        q=m.unembed(g[i:i+chunk]) if h is not gold else p
        w=y[i:i+chunk]
        b=p.argmax(1)
        p=p.log_softmax(1);q=q.log_softmax(1)
        vals.append(t.stack([b==q.argmax(1),b==w,-p.gather(1,w[:,None]).view(-1),
                         (q.exp()*(q-p)).sum(1)],-1).cpu().numpy())
    return np.concatenate(vals).reshape(len(truth),-1,4)
def record(dest,rows,fn='summary'):
    with open(dest/(fn+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@t.inference_mode()
def pilot(tag='stories',train='storycal',test='storydev',n=2,nq=4,T=128,ks=(4,2),dev='cpu',dest='reports/native/dev',methods=None):
    tic=time.monotonic();m=model(tag,dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    v=ids(m,train,n,T);u=ids(m,test,nq,T)
    z,p=trace(m,t.cat([v,u]))
    cal=([x[:n] for x in z],p[:n]);target=([x[n:] for x in z],p[n:])
    z=target[0];goal=z[-1];gold=m.exit(goal)
    rows=[]
    def measure(k,name,x):
        h=gold if name=='native' else m.exit(x)
        R=evaluate(m,h,u,gold)
        a,b,c,d=R.astype('d').mean((0,1))
        raw=mag(z[k]-goal).square().mean()
        residual=float((mag(x-goal).square().mean()/raw.clamp(min=1e-12)).sqrt())
        row=dict(model=tag,train=train,test=test,n=n,nq=nq,T=T,k=k,key=name,agree=a*100,accuracy=b*100,nll=c,kl=d,ppl=np.exp(c),rel=residual)
        rows.append(row);record(dest,rows)
        np.savez_compressed(dest/f'{k}-{name}.npz',values=R)
        print(k,name,'acc,nll,kl,err',np.round([100*b,c,d,residual],5).tolist(),round(time.monotonic()-tic,1),flush=True)
    measure(m.L,'native',goal)
    if methods is None:
        methods=['raw','offset','repeat','diag','global-path','path','last','last2','wrong']
        if tag=='stories':methods+=['anchor','code','known','codefit','inject','global-all','all']
    for k in ks:
        short=target[0][:k+1],target[1]
        for name,h in estimators(m,cal,short,k,methods):measure(k,name,h)
    return rows
if __name__=='__main__':
    t.set_num_threads(1);pilot()
