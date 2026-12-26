"""Cross-model one-scalar retiming. No text, positional hints or natural prompts during selection."""
import math,collections,contextlib,csv,hashlib,time,sys,gc,json,os
from pathlib import Path
from dataclasses import dataclass,asdict
import torch as t
import torch.nn.functional as F
import numpy as np
from family import BaseLoop,REVISIONS
from lee import Lee,SOURCES,get,sha
SOURCES['lee4']=('ml-ryanlee/ldepth-looped-4x4-1e18-d896','8850a46e5fad3e5a518390d3f400c9602cec28fb')
LEE={'lee':'a7e31984bb9d99a804366996b24db11a29c0656b4c63e295f147ecd2feaa6fa8','lee4':'49aa1562331eeefe104c6af52d364e39a9f52715f3470151543b365f696d9a12'}
SCALES=(.5,2.,4.,8.,12.,16.,24.,32.,48.,64.,96.,-8.,-24.,-48.)
SEEDS=(466418,992234,811205,711281)
MAIN=['5x4','4x5','2_2x9_0','2_3x6_0','1_3x6_1','1_1x19_0','0_1x19_1','0_2x9_2','1_2x9_1','0_3x6_2']
OTHERS=['5_5x3_0','4_5x3_1','3_5x3_2','2_5x3_3','1_5x3_4','0_5x3_5']
@dataclass(frozen=True)
class Tweak:
    key:str
    r:int
    c:int
    w:float
    v:float
    @property
    def loc(self):return (self.key,self.r,self.c)
    def asdict(self):return asdict(self)
    @property
    def delta(self):return self.v-self.w
NONE=Tweak('',-1,-1,0.,0.)
def cast(v):return float(t.tensor(v,dtype=t.bfloat16))
def point(m,seed,n,solo):
    v=50256 if m.tag in LEE else 128000
    a=np.random.default_rng(seed).choice(v,n,replace=False)
    return t.as_tensor(a,device=m.dev).view(-1,1) if solo else t.as_tensor(a,device=m.dev).view(1,-1)
def columns(m):
    if m.tag in LEE:
        return {typ:[f'model.stack.layers.{i}.ffn.{s}' for i in range(m.core)] for typ,s in [('gate','w1'),('up','w3')]}
    return {typ:[f'model.layers.layers.{i}.mlp.{typ}_proj' for i in range(m.core)] for typ in ('gate','up')}
def array(m,name):return m.w[name+'.weight']
def budget(m):return math.floor(.8*m.L+.5)
def serialize(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False))
def dump_csv(p,rows):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

@contextlib.contextmanager
def assign(m,q):
    if q!=NONE:
        p=array(m,q.key)[q.r,q.c]
        assert float(p)==q.w and cast(q.v)==q.v
        p.fill_(q.v)
    try:yield
    finally:
        if q!=NONE:p.fill_(q.w)
@contextlib.contextmanager
def intercept(m,fn):
    prior=m.linear
    m.linear=lambda x,name:fn(x,name,prior(x,name))
    try:yield
    finally:m.linear=prior
@contextlib.contextmanager
def changes(m,ops,positions='all'):
    # Separate coordinate per batch shard. This is used only for candidate sweeps and causal controls.
    groups=collections.defaultdict(list)
    for i,op in enumerate(ops):
        if op!=NONE:groups[op.key].append([i,op.r,op.c,op.delta])
    codes={}
    for key,rows in groups.items():
        i,r,c,d=zip(*rows)
        a,b,j=[t.tensor(w,device=m.dev,dtype=t.long) for w in (i,r,c)]
        codes[key]=a,b,j,t.tensor(d,device=m.dev,dtype=t.float32)
    def patch(x,key,out):
        if key in codes:
            z=out.view(len(ops),-1,x.shape[1],out.shape[-1])
            v=x.view(len(ops),-1,*x.shape[1:])
            a,b,j,d=codes[key]
            add=v[a,:,:,j]*d[:,None,None]
            if positions=='first':add[:,:,1:]=0.
            elif positions=='rest':add[:,:,0]=0.
            else:assert positions=='all'
            z[a,:,:,b]+=add
        return out
    with intercept(m,patch):yield
def path(m,start,k):
    h=start;pts=[h]
    for i in range(k):
        h=m.step(h,None,i);pts.append(h)
    return pts
def logp(m,h):
    return m.unembed(m.exit(h)[:,4:-1]).log_softmax(-1)
def first(m,start,k):
    reads=[]
    def record(x,name,y):
        if name.endswith('.v_proj'):reads.append(y.squeeze(1))
        return y
    with intercept(m,record):pts=path(m,start,k)
    assert len(reads)==k*m.core
    return t.stack(pts,1).squeeze(2),t.stack(reads,1).reshape(len(start),k,m.core,-1)
def goal(m,start,k):
    z,v=first(m,start,m.L)
    a=max(1,k//3)
    ix=t.arange(k+1,device=m.dev)
    clock=(ix+(ix-a).clamp(min=0)*(m.L-k)/(k-a)).float()
    def interp(h,times):
        u=times.floor().long();w=times.ceil().long().clamp(max=h.size(1)-1)
        return t.lerp(h.index_select(1,u),h.index_select(1,w),(times-u).view(1,-1,*([1]*(h.ndim-2))))
    return interp(z,clock),interp(v,clock[:-1])
def cost(state,ref):
    z,values=state;a,b=ref
    z=z.view(-1,*a.shape);values=values.view(-1,*b.shape)
    ang=1-F.cosine_similarity(z[...,1:,:],a[...,1:,:],dim=-1)
    def loglen(v):return v[...,1:,:].norm(dim=-1).clamp(min=1e-6).log()
    mag=(loglen(z)-loglen(a)).square()
    err=(values-b).square().sum(-1)/b.square().sum(-1).clamp(min=.01)
    return (ang+.08*mag+err.mean(-1)).mean((-1,-2))
def kl(p,q):return (p.exp()*(p-q)).sum(-1)
def gradient(m,k,branch):
    with t.no_grad():
        solo=branch=='first'
        inp=point(m,SEEDS[0 if solo else 1],6 if solo else 24,solo)
        x=m.enter(inp)[0]
        if solo:ref=goal(m,x,k)
        else:ref=logp(m,path(m,x,m.L)[-1])
    specs=columns(m);weights=[array(m,key) for keys in specs.values() for key in keys]
    for p in weights:p.grad=None;p.requires_grad_(True)
    with t.enable_grad():
        if solo:err=cost(first(m,x,k),ref).mean()
        else:err=kl(ref,logp(m,path(m,x,k)[-1])).mean()
        loss=float(err.detach());assert np.isfinite(loss)
        err.backward()
    tape=[]
    with t.no_grad():
        for typ,keys in specs.items():
            for key in keys:
                p=array(m,key);p.requires_grad_(False)
                grad=p.grad;p.grad=None
                assert grad is not None
                scale=float(p.square().mean().sqrt())
                for label in ('relative','absolute'):
                    score=grad.abs() if label=='absolute' else (grad*p).abs()
                    top=score.flatten().topk(2).indices.tolist()
                    for index in top:
                        r,c=divmod(index,p.size(1))
                        tape.append(dict(branch=branch,typ=typ,label=label,key=key,r=r,c=c,scale=scale,
                                w=float(p[r,c]),score=float(score[r,c]),grad=float(grad[r,c]),start=loss))
    return tape

def grid(tape,quick=False):
    found=set();winners=[];choices=[]
    for typ in ('up','gate'):
        for label in ('relative','absolute'):
            pool=[r for r in tape if r['typ']==typ and r['label']==label]
            pool.sort(key=lambda i:(-i['score'],i['key'],i['r'],i['c']))
            for r in pool:
                loc=r['key'],r['r'],r['c']
                if loc in found:continue
                found.add(loc);break
            else:raise KeyError(typ)
            winners.append(r)
            factor=math.copysign(max(abs(r['w']),r['scale']),r['grad'])
            for mult in ((24.,-24.) if quick else SCALES):
                choices.append(Tweak(*loc,r['w'],cast(r['w']-mult*factor)))
    return winners,choices

@t.no_grad()
def sweep(m,k,ops,limit=12):
    a=point(m,SEEDS[2],6,True);b=point(m,SEEDS[3],24,False)
    x=m.enter(a)[0];y=m.enter(b)[0]
    h=goal(m,x,k)
    lp=logp(m,path(m,y,m.L)[-1])
    rows=[]
    for i in range(0,len(ops),limit):
        batch=ops[i:i+limit];n=len(batch)
        with changes(m,batch):
            score=cost(first(m,x.repeat(n,1,1),k),h)
            u=logp(m,path(m,y.repeat(n,1,1),k)[-1])
            val=kl(lp,u).mean(-1)
        assert score.shape==val.shape==(n,) and t.isfinite(score).all() and t.isfinite(val).all()
        for q,s,v in zip(batch,score,val):
            rows.append(dict(**q.asdict(),first_loss=float(s),noise_kl=float(v)))
    return rows

def select(m,dest,quick=False):
    started=time.perf_counter();k=budget(m)
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    tape=[];winners=[];choices={}
    for branch in ['first','noise']:
        gains=gradient(m,k,branch)
        leaders,choices[branch]=grid(gains,quick)
        tape.extend(gains);winners.extend(leaders)
        print(m.tag,branch,'grad',round(gains[0]['start'],5),'leaders',[(v['key'],v['r'],v['c']) for v in leaders],
              round(time.perf_counter()-started,1),flush=True)
    dump_csv(dest/'grad.csv',tape);dump_csv(dest/'leaders.csv',winners)
    ops=list(dict.fromkeys([NONE]+choices['first']+choices['noise']))
    rows=sweep(m,k,ops)
    for r,q in zip(rows,ops):
        for key in ['first','noise']:r[key]=int(q in choices[key] or q==NONE)
    dump_csv(dest/'grid.csv',rows)
    plan={}
    for name,pool,criterion in [('dial','first','noise_kl'),('baseline','noise','noise_kl'),('blind','first','first_loss')]:
        ix=min([i for i,r in enumerate(rows) if r[pool]],key=lambda j:rows[j][criterion])
        plan[name]=ops[ix]
        print(m.tag,name,round(rows[0][criterion],6),round(rows[ix][criterion],6),plan[name],flush=True)
    meta=dict(tag=m.tag,lead=m.lead,core=m.core,L=m.L,K=k,tail=m.tail,seconds=time.perf_counter()-started,
              seeds=SEEDS,steps=len(rows),policy={key:v.asdict() for key,v in plan.items()})
    serialize(dest/'selected.json',meta)
    return plan

def getmodel(tag,dev='cpu'):
    if tag in LEE:
        assert sha(get(tag,'model.safetensors'))==LEE[tag]
        return Lee(dev,tag=tag)
    return BaseLoop(tag,dev)

@t.no_grad()
def test(m,recipe,quick=True):
    ids=point(m,SEEDS[3],24,False);x=m.enter(ids)[0];k=budget(m)
    if quick:ids=ids[:,:12];x=m.enter(ids)[0]
    def run():return path(m,x,k)[-1]
    original=run()
    bank=[NONE,recipe['dial'],recipe['baseline'],recipe['blind']]
    with changes(m,bank):batch=path(m,x.repeat(len(bank),1,1),k)[-1]
    for i,q in enumerate(bank):
        with assign(m,q):changed=run()
        err=float((changed-batch[i:i+1]).norm()/changed.norm())
        print('check',i,round(err,9),flush=True)
        assert err<4e-4
        if i==1:
            with changes(m,[q],'first'):first_only=run()
            with changes(m,[q],'rest'):rest=run()
            e=float((changed[:,0]-first_only[:,0]).norm()/changed[:,0].norm())
            f=float((batch[0,0]-rest[0,0]).norm()/rest[0,0].norm())
            assert max(e,f)<4e-4
    # Matmul rounding can vary with the batch size. Test restoration at exactly the input shape.
    assert t.equal(original,run())
if __name__=='__main__':
    t.set_num_threads(1)
    tag=sys.argv[1]
    m=getmodel(tag)
    dest=Path('reports/native/group-'+tag)
    plan=select(m,dest,'quick' in sys.argv)
    test(m,plan)
