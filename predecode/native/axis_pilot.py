"""BO. Compare timing sources matched by length and by where they enter."""
from axis_prefix import *
from texts import tokens,Tokenizer
from llama import Llama
import ourdata
from types import SimpleNamespace
import hashlib

DIR=Path('reports/native/axis')
def load(tag):
    if tag=='muon':
        m=Llama('cpu')
        return SimpleNamespace(model=m,embed=m.E,head=m.head,tok=m.tok,ln=m.exit,short=8,L=10,
                               step=lambda x:m.step(x,None,0))
    if tag=='ouro':
        m=lowmem(filename())
        return SimpleNamespace(model=m,embed=m.embedding,head=m.output,tok=ourdata.tokenizer(),
                               ln=m.read,short=3,L=4,step=m.step)
    raise ValueError(tag)
def candidates(tag):
    file=DIR/(tag+'-candidate.npz')
    scores=list(csv.DictReader(open(DIR/(tag+'-signal.csv'))))
    key=min([r for r in scores if int(r['nonzero'])==1],key=lambda r:float(r['joint']))['key']
    with np.load(file) as r:
        bank={k:t.as_tensor(q) for k,q in zip(r['labels'],r['embeddings'])}
        return {k:bank[k] for k in ('one','norm','round','token','zero','flip','other','axis4','axis16','axis64','axis256','axis1024')},key,bank[key]

def apply(x,f,n):
    for _ in range(n):x=f(x)
    return x

def embed_and_steps(a,u):
    x=a.embed[u].float()
    y=apply(x,a.step,a.short)
    z=apply(y,a.step,a.L-a.short)
    yield 'full',a.ln(z)
    yield 'raw',a.ln(y)
    q=apply(x[:,:1],a.step,2)
    y=apply(t.cat((q,x[:,1:]),1),a.step,a.short)
    yield 'H2',a.ln(y)
def augmented(a,u,bank,mode):
    x=a.embed[u].float()
    values=t.stack(list(bank.values())).to(x)
    B,T,D=x.shape;M=len(values)
    prefix=values[:,None,None].expand(M,B,1,D)
    suffix=x[None].expand(M,B,T,D)
    assert mode in ('prepend','replace')
    offset=int(mode=='prepend')
    extended=t.cat([prefix,suffix[:,:,1-offset:]],2)
    h=apply(extended.flatten(0,1),a.step,a.short)
    z=a.ln(h[:,offset:])
    return z.reshape(M,B,T,D)

def reductions(bank,head,gold,left,slice_rows=18):
    """Chunked full-vocabulary comparison, every token retained."""
    q=bank[:,:,left:].reshape(len(bank),-1,bank.shape[-1])
    y=gold[:,left:].reshape(-1)
    assert q.shape[1]==len(y)
    pieces=[]
    for j in range(0,len(q),slice_rows):
        v=q[j:j+slice_rows]
        scores=F.linear(v,head)
        logp=scores.log_softmax(-1)
        if not j:ref=logp[:1];prob=ref.exp();best=ref.argmax(-1)
        win=scores.argmax(-1)
        kl=(prob*(ref-logp)).sum(-1)
        loss=-logp.gather(-1,y[None,:,None].expand(len(v),-1,1)).squeeze(-1)
        pieces.append(t.stack([loss,(win==y).float(),(win==best).float(),kl],-1))
        del scores,logp
    return t.cat(pieces)
@t.inference_mode()
def pilot(tag):
    tic=time.monotonic()
    report=lambda *v:print(round(time.monotonic()-tic,2),tag,*v,flush=True)
    spec,key,best=candidates(tag)
    report('closest',key,float(best.norm()))
    if not any(t.equal(best,q) for q in spec.values()):spec['nearest']=best
    spec['minus']=spec['round']-spec['one']
    a=load(tag)
    ref=t.as_tensor(tokens(a,'validation',1,48));report('input',hashlib.sha256(ref.numpy().tobytes()).hexdigest())
    u=ref[:,:-1];y=ref[:,1:]
    bank=dict(embed_and_steps(a,u))
    report('teachers')
    for mode in ['prepend','replace']:
        group=spec.copy() if mode=='prepend' else {k:spec[k] for k in ('one','norm','round','zero','minus')}
        defs=augmented(a,u,group,mode)
        for k,r in zip(group,defs):bank[mode+'-'+k]=r
        report(mode,len(group))
    head=a.head
    del a
    gc.collect()
    h=head.float()
    scores=reductions(t.stack(list(bank.values())),h,y,4,4)
    assert t.isfinite(scores).all() and scores[0,:,3].abs().max()<1.e-5
    np.savez_compressed(DIR/(tag+'-pilot.npz'),labels=list(bank),scores=scores.cpu().numpy())
    out=[]
    for k,data in zip(bank,scores):
        nll,acc,agree,kl=data.double().mean(0).tolist()
        out.append(dict(model=tag,key=k,n=len(data),nll=nll,acc=100*acc,agree=100*agree,kl=kl))
        report(k,np.round([nll,100*acc,100*agree,kl],4))
    emit(DIR/(tag+'-pilot.csv'),out)
if __name__=='__main__':
    t.set_num_threads(1)
    for tag in sys.argv[1:]:pilot(tag)
