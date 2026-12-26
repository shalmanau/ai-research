"""Static edits of a single parameter. Selection sees only the autonomous recurrence at position zero."""
from single import First,t,F,np,time,Path
import json,csv,math,itertools,sys
from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class Edit:
    matrix:str
    row:int
    col:int
    before:float
    after:float
    @property
    def delta(self):return self.after-self.before
    @property
    def address(self):return self.matrix,self.row,self.col
    def summary(self):return asdict(self)
def bf(x):return float(t.tensor(x,dtype=t.bfloat16))
def entry(a,j,k):return a[j,k] if k>=0 else a[j]

def set_value(m,edit,undo=False):
    key=edit.matrix
    if key not in m.w:key='model.layers.layers.'+key+'.weight'
    w=m.w[key]
    old=entry(w,edit.row,edit.col)
    u,v=(edit.after,edit.before) if undo else (edit.before,edit.after)
    assert float(old)==u and v==bf(v)
    old.fill_(v)
def save_csv(fname,rows):
    with open(fname,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

def direct(m,h,n):
    # All projections read the same weights on every step, for every token.
    states=[h];messages=[]
    for i in range(n):
        values=[]
        for j in ('0.','1.'):
            def W(name):return m.w[j+name]
            def norm(name):return F.rms_norm(h,(1536,),W(name),1e-5)
            v=F.linear(norm('input_layernorm'),W('self_attn.v_proj'))
            values.append(v)
            repeats=v.reshape(*v.shape[:-1],3,128).repeat_interleave(4,-2).flatten(-2)
            h=h+F.linear(repeats,W('self_attn.o_proj'))
            y=norm('post_attention_layernorm')
            f=F.silu(F.linear(y,W('mlp.gate_proj')))*F.linear(y,W('mlp.up_proj'))
            h=h+F.linear(f,W('mlp.down_proj'))
        messages.append(t.stack(values,-2))
        states.append(h)
    return t.stack(states,-2),t.stack(messages,-3)
def targets(m,h,n=10):
    with t.no_grad():
        a,b=direct(m,h,n)
        return a,b
def stretched(z,k,warm=3):
    i=t.arange(k+1,device=z.device)
    return (i+(i-warm).clamp(min=0)*(10.-k)/(k-warm)).float()
def target_score(z,msg,ref):
    # Shapes are [edits, seeds, time, D] and [edits, seeds, time, block, projection].
    k=z.shape[-2]-1
    old,values=ref
    clock=stretched(z,k)
    def interp(x,d):
        p=clock if d==2 else clock[:-1]
        l=p.floor().long();r=p.ceil().long().clamp(max=x.shape[-d]-1)
        return t.lerp(x.index_select(-d,l),x.index_select(-d,r),(p-l).view(len(p),*([1]*(d-1))))
    a=interp(old,2)
    b=interp(values,3)
    # Terminal state can be almost orthogonal already. Include its radial distance but
    # never take an inverse cosine of a nearly identical vector in the gradient.
    cos=1-F.cosine_similarity(z[...,1:,:],a[...,1:,:],-1)
    radial=((z[...,1:,:].norm(dim=-1).clamp(min=1e-6).log()-a[...,1:,:].norm(dim=-1).clamp(min=1e-6).log())**2)
    var=(msg-b).square().sum(-1)/b.square().sum(-1).clamp(min=.01)
    err=cos+.08*radial+var.mean(-1)
    return err.mean((-1,-2))

def sensitivity(m,x,k=8):
    goal=targets(m,x)
    for w in m.w.values():
        w.requires_grad_(True);w.grad=None
    z,d=direct(m,x,k);err=target_score(z,d,goal)
    err.backward()
    result=[]
    with t.no_grad():
        for key,w in m.w.items():
            w.requires_grad_(False)
            g=w.grad;w.grad=None
            std=float(w.square().mean().sqrt());mx=float(w.abs().max())
            for kind,rank in [('abs',g.abs()),('rms',g.abs()*w.abs())]:
                ids=rank.flatten().topk(4)[1].tolist()
                for ix in ids:
                    a,b=divmod(ix,w.shape[1]) if w.ndim>1 else (ix,-1)
                    d=float(entry(g,a,b));original=float(entry(w,a,b))
                    result.append(dict(matrix=key,row=a,col=b,before=original,kind=kind,grad=d,std=std,absolute_max=mx,
                                       norm_score=abs(d)*std,score=abs(d*original),loss=float(err)))
    return sorted(result,key=lambda r:-max(r['score'],r['norm_score']))
def source_ids(n=4,seed=886203):
    return np.random.default_rng(seed).choice(128000,size=n,replace=False)
def rank(out='reports/native/knob',n=4):
    start=time.monotonic();dest=Path(out);dest.mkdir(exist_ok=True,parents=True)
    m=First();x=m.enter(source_ids(n))
    table=sensitivity(m,x,8)
    save_csv(dest/'sensitivity.csv',table)
    print('start loss',table[0]['loss'],'n',n,'seed IDs',source_ids(n),'elapsed',round(time.monotonic()-start,1),flush=True)
    for r in table[:14]:
        print(*[r[k] for k in ('matrix','row','col','before','grad','std','absolute_max','score','norm_score')],flush=True)
if __name__=='__main__':t.set_num_threads(1);rank()
