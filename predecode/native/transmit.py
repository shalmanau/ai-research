"""Measure and manipulate the contribution of the first token's V to other tokens.

A value perturbation is exactly a projection of a fixed vector times the
head-specific attention mass. We compare this to a fixed mean transmission.
"""
from switch import *
from rates import addend
from clockwork import load
from types import SimpleNamespace
def repeat_vectors(D):
    # (..., KV heads, channels) -> (..., query heads, channels)
    return D.repeat_interleave(4,-2)
def split_qkv(m,x,j):
    s=f'model.layers.layers.{j}.'
    y=m.norm(x,s+'input_layernorm')
    return s,[m.linear(y,s+'self_attn.'+a+'_proj') for a in ('q','k','v')]
def project(m,w,j):
    return m.linear(w,f'model.layers.layers.{j}.self_attn.o_proj')
def coefficients(m,q,k):
    n,T,_=q.shape
    c,s=m.cs[:T],m.sn[:T]
    def R(u):
        a,b=u.reshape(n,T,-1,m.d).transpose(1,2).chunk(2,-1)
        return t.cat([a*c-b*s,b*c+a*s],-1)
    Q=R(q);K=R(k).repeat_interleave(4,1)
    z=(Q@K.transpose(-1,-2))*(m.d**-.5)
    z.masked_fill_(t.ones(T,T,dtype=t.bool,device=q.device).triu(1),-t.inf)
    return z.softmax(-1)[...,0].transpose(1,2)
def condense(D,masses):
    # D is [batch, 3, 128], masses [batch (or 1), tokens (or 1), query]
    return (repeat_vectors(D)[:,None]*masses[...,None]).flatten(-2)
def save_first(x,normal,delta):
    return x+t.cat([normal[:,:1],delta[:,1:]],1)
def intervene(m,x,j,D,weights=None):
    """Use actual attention gates or a [batch,12] array of fixed read probabilities."""
    s,(q,k,v)=split_qkv(m,x,j)
    if weights is None:
        altered=t.cat([v[:,:1]+D.flatten(1)[:,None],v[:,1:]],1)
        y=att(q,k,altered,m.cs,m.sn,m.d)
        pos0=repeat_vectors(v[:,0].reshape(len(x),3,128)).flatten(1)
        y=t.cat([pos0[:,None],y[:,1:]],1)
        h=x+project(m,y,j)
    else:
        y=att(q,k,v,m.cs,m.sn,m.d)
        bias=condense(D,weights[:,None])
        d=project(m,y,j)
        h=x+t.cat([d[:,:1],d[:,1:]+project(m,bias,j)],1)
    return h+addend(m,h,2*j+1)
def perturb(m,x,operations,E=None):
    for i,op in enumerate(operations):
        for j in (0,1):
            x=intervene(m,x,j,op[j],None if E is None else E[i,j])
    return x
def actual(m,x,k,start,D,E=None):
    # B windows across each of P policies
    P=len(D);B=len(x)
    assert D.shape[1:]==(k-start,2,3,128)
    V=D.permute(1,2,0,3,4).repeat_interleave(B,2)
    if E is not None:
        assert E.shape==(P,k-start,2,12)
        E=E.permute(1,2,0,3).repeat_interleave(B,2)
    return perturb(m,x.repeat(P,1,1),V,E).view(P,*x.shape)
def mass(m,x,j,D=None,check=False):
    s,(q,k,v)=split_qkv(m,x,j)
    r=coefficients(m,q,k)
    baseline=att(q,k,v,m.cs,m.sn,m.d)
    dh=project(m,baseline,j)
    next0=x+dh
    next0=next0+addend(m,next0,2*j+1)
    if D is None:return next0,r
    D=D[None].expand(len(x),-1,-1)
    cond=condense(D,r)
    if check:
        adjusted=v.clone();adjusted[:,0]+=D.reshape(len(x),-1)
        direct=att(q,k,adjusted,m.cs,m.sn,m.d)
        err=float(error(direct,baseline+cond))
        assert err<1.e-5,err
    direct=project(m,cond,j)
    return next0,r,direct
def stats(inc,weight,delta,bench):
    obs=inc.double().reshape(-1,inc.shape[-1])
    q=t.linalg.svdvals(obs)**2
    total=obs.square().sum()
    center=obs.mean(0,keepdim=True)
    ref=delta.double().reshape(obs.shape).mean(0,keepdim=True)
    out=dict(energy=float(t.sqrt(total/len(obs))),coherent=float(center.square().sum()*len(obs)/total),
             first=float(q[0]/total),first3=float(q[:3].sum()/total),alignment=float(F.cosine_similarity(center,ref).item()))
    if bench is not None:
        out['atten_err']=float(t.sqrt((obs-bench.double().reshape(1,-1)).square().sum()/total))
        out['atten_cos']=float(F.cosine_similarity(center,bench.double().reshape(1,-1)).item())
    else:out.update(atten_err='',atten_cos='')
    return out
@t.no_grad()
def analyze(m,z,tag,V,start=3,W=None):
    rows=[];paths=[];vectors=[];heads=[]
    for i in range(len(V)):
        x=z[start+i];group=[];vec=[]
        for j in (0,1):
            D=V[i,j]
            h,r,inc=mass(m,x,j,D,True)
            w=r[:,4:];d=inc[:,4:]
            coef=w.flatten(0,1).mean(0)
            for q in range(12):
                a=w[:,:,q].flatten().double()
                heads.append(dict(tag=tag,step=i+start+1,block=j,head=q,mean=float(a.mean()),
                                  median=float(a.median()),std=float(a.std()),p10=float(a.quantile(.1)),p90=float(a.quantile(.9))))
            direction=project(m,condense(D[None],coef[None,None]),j)[0,0]
            assert error(direction,d.mean((0,1))).item()<.0001
            base=project(m,condense(D[None],W[i,j][None,None]),j) if W is not None else None
            rows.append(dict(text=tag,step=i+start+1,block=j,**stats(d,w,(h-x)[:,4:],base)))
            group.append(coef);vec.append(direction)
            x=h
        paths.append(t.stack(group));vectors.append(t.stack(vec))
        assert error(x,z[start+i+1]).item()<.0002
    return rows,heads,t.stack(paths),t.stack(vectors)
def coefficient_model():
    from safetensors import safe_open
    from llama import Llama
    m=Llama.__new__(Llama);m.dev='cpu';m.dtype=t.float32;m.w={}
    cfg=json.loads(get('llama','config.json').read_text())
    m.tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    m.cs,m.sn=phases(m.d,cfg['rope_theta'],2048,m.dev,cfg['rope_scaling'])
    with safe_open(get('llama','model.safetensors'),framework='pt',device='cpu') as fo:
        m.E=fo.get_tensor('model.embed_tokens.weight')
        for k in fo.keys():
            if k.startswith('model.layers.layers.'):m.w[k]=fo.get_tensor(k).float()
    return m
@t.no_grad()
def main(dest='reports/native/transmit'):
    t.set_num_threads(1)
    path=Path(dest);path.mkdir(parents=True,exist_ok=True)
    m=coefficient_model()
    D=t.tensor(np.load('reports/native/switch/noise-8.npz')['change'])
    V=D[:,:,1];rng=synth(m,'noise',24)
    z,_=m.trajectory(rng,8)
    rows,heads,W,B=analyze(m,z,'random24',V)
    np.savez_compressed(path/'noise24.npz',V=V.numpy(),weight=W.numpy(),bias=B.numpy())
    for tag in ('validation','noise','train','blank'):
        z,_=load('llama',tag,2,128,10)
        values,parts,coef,hints=analyze(m,z,tag,V,W=W)
        rows+=values;heads+=parts
        print(tag,[[r['step'],r['block'],round(r['coherent'],3),round(r['atten_err'],3)] for r in values],flush=True)
        write(path/'effects.csv',rows)
        write(path/'mass.csv',heads)
if __name__=='__main__':main()
