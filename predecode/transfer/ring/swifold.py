"""Static down-projection changes and inexpensive sublayer mixtures in a frozen looped Llama."""
import os,time,csv,json,math,sys,resource,hashlib,importlib.metadata as md
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from stories import att
from family import BaseLoop,REVISIONS
from panel import matrix
from texts import data,tokens
from source import sha,get
from hstart import advance,sample,digest,write,REPORT,T
DEPTHS=(5,6,7,8)
FAMILIES={
    'projection':('g005','g05','g5'),
    'compact':('mlp','dual','dual-global'),
    'branches':('branch','branch-global'),
    'reference':('state','bias','repeat','affine','affine-global','path','ridge')}
def error(x,y):
    return float((x-y).norm()/y.norm().clamp(min=1e-10))
def tensor_sha(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
def W(m):return m.w['model.layers.layers.1.mlp.down_proj.weight']

def observed_step(m,h,static=None):
    """Expose the factors of the two residual blocks. static performs a genuine projection swap."""
    a=[]
    for j in range(2):
        stem=f'model.layers.layers.{j}.'
        y=m.norm(h,stem+'input_layernorm')
        q,k,v=[m.linear(y,stem+'self_attn.'+c+'_proj') for c in 'qkv']
        attention=m.linear(att(q,k,v,m.cs,m.sn,m.d),stem+'self_attn.o_proj')
        a.append(attention);r=h+attention
        y=m.norm(r,stem+'post_attention_layernorm')
        g=F.silu(m.linear(y,stem+'mlp.gate_proj'))*m.linear(y,stem+'mlp.up_proj')
        if j==1 and static is not None:
            weight,bias,s=static
            h=(r if s is None else s*r)+F.linear(g,weight,bias)
            return h,r[:,0]+F.linear(g[:,0],W(m))
        mlp=m.linear(g,stem+'mlp.down_proj')
        a.append(mlp);h=r+mlp
    return h,dict(g=g,r=r,parts=a)

def trace(m,u,n,points,promote=0):
    x,_=m.enter(u)
    if promote:
        x=x.clone();x[:,0]=advance(m,x[:,0],promote)
    z=[x];details={}
    for i in range(1,n+1):
        if i in points:
            y,details[i]=observed_step(m,z[-1])
        else:y=m.step(z[-1],None,i-1)
        z.append(y)
    return z,details

def prefix(tape,i):
    z,q=tape
    return z[:i+1],q[i]
def feature(z,q,method):
    name=method.removesuffix('-global')
    if name=='mlp':return [q['parts'][3]]
    if name=='dual':return [q['r'],q['parts'][3]]
    if name=='branch':return [z[-1],*q['parts']]
    if name=='affine':return [z[-1],z[-1]-z[-2]]
    if name=='path':return [z[0]]+[v-u for u,v in zip(z,z[1:])]
    raise KeyError(method)
def selected(x):
    return x[:,4:].flatten(0,1)
def diagonal(x,y,shared=False):
    """Ridge on centered features, same diagonal regularization as native.short.fit."""
    n,d=y.shape;tensor=t.stack([selected(z) for z in x],-1)
    f=tensor.shape[-1]
    center=tensor.mean(0);mu=y.mean(0)
    tensor=tensor-center;y=y-mu
    if shared:A=tensor.reshape(1,-1,f);B=y.reshape(1,-1,1)
    else:A=tensor.transpose(0,1);B=y.T.unsqueeze(-1)
    gram=A.transpose(1,2)@A
    rhs=A.transpose(1,2)@B
    mat=gram+.03*t.diag_embed(gram.diagonal(dim1=-2,dim2=-1).clamp(min=1e-10))
    weight=t.linalg.solve(mat,rhs)[:,:,0]
    return weight.T.contiguous(),(mu-(center*weight).sum(-1))
def dense(x,y,alpha):
    """Dual ridge, X:[positions,F], Y:[positions,D]. Returns output-major correction."""
    mx=x.mean(0);my=y.mean(0)
    X=x-mx;Y=y-my
    if len(X)<=X.shape[1]:
        kernel=X@X.T
        kernel.diagonal().add_(alpha*kernel.diagonal().mean())
        A=X.T@t.linalg.solve(kernel,Y)
    else:
        gram=X.T@X
        gram.diagonal().add_(alpha*(gram.diagonal().sum()/len(X)))
        A=t.linalg.solve(gram,X.T@Y)
    return A.T.contiguous(),(my-mx@A)
def fit(m,tape,target,k,i,method,style,source='train'):
    z,q=prefix(tape,i)
    y=selected(target-z[-1])
    fit={}
    if method in ('state','repeat'):pass
    elif method=='bias':fit['b']=y.mean(0)
    elif method=='ridge':
        fit['W'],fit['b']=dense(selected(z[-1]),y,.05)
    elif method.startswith('g'):
        alpha={'g005':.005,'g05':.05,'g5':.5}[method]
        delta,bias=dense(selected(q['g']),y,alpha)
        fit['W']=W(m)+delta;fit['b']=bias
    else:
        fit['a'],fit['b']=diagonal(feature(z,q,method),y,method.endswith('-global'))
    return dict(k=k,i=i,method=method,style=style,source=source,fit=fit)
def describe(rule):
    data={k:v for k,v in rule.items() if k!='fit'}
    data['hashes']={k:tensor_sha(v) for k,v in rule['fit'].items()}
    data['shapes']={k:list(v.shape) for k,v in rule['fit'].items()}
    data['extra_params']=sum(v.numel() for v in rule['fit'].values())
    return data
def static_matrix(m,rule):
    f=rule['fit'];name=rule['method']
    if name.startswith('g'):return f['W'],f['b'],None
    if name in FAMILIES['compact']:
        scale=1.+f['a']
        s=None if name=='mlp' else scale[0]
        return W(m)*scale[-1,:,None],f['b'],s
    return None

def transfer(m,snapshot,rule):
    """Only z through i and intermediate values from that same step enter this function."""
    z,q=snapshot
    i=rule['i'];k=rule['k'];assert len(z)==i+1
    method=rule['method'];f=rule['fit']
    x=z[i]
    if method=='state':return x
    if method=='bias':return x+f['b']
    if method=='repeat':return x+(10-k)*(x-z[i-1])
    if method=='ridge':return x+F.linear(x,f['W'],f['b'])
    if method.startswith('g'):
        return q['r']+F.linear(q['g'],f['W'],f['b'])
    h=x+f['b']
    for a,v in zip(f['a'],feature(z,q,method)):h=h+a*v
    return h

def tail(m,h,n):
    for j in range(n):h=m.step(h,None,j)
    return h
def apply(m,snapshot,rule,anchor,fix='clock'):
    z,q=snapshot
    h=transfer(m,snapshot,rule)
    if fix!='all':
        assert fix in ('clock','keep')
        h=h.clone();h[:,0]=anchor if fix=='clock' else z[-1][:,0]
    return tail(m,h,rule['k']-rule['i'])
def isolated(m,x):
    seq=[x[:,0]]
    for j in range(10):seq.append(advance(m,seq[-1],1))
    return seq

class Deploy:
    """No teacher states or calibration data. Static variants use one replacement projection."""
    def __init__(self,m,rule):
        self.m=m;self.rule=rule;self.static=static_matrix(m,rule)
    def __call__(self,u):
        m=self.m;rule=self.rule
        i=rule['i'];k=rule['k'];r=10-k
        x,_=m.enter(u)
        if rule['style']=='start':
            x=x.clone();x[:,0]=advance(m,x[:,0],r)
        h=tail(m,x,i-1)
        if self.static is not None:h,pos=observed_step(m,h,self.static)
        else:
            assert rule['method'] in FAMILIES['branches']
            h,q=observed_step(m,h)
            pos=h[:,0]
            h=transfer(m,([None]*i+[h],q),rule)
        h[:,0]=advance(m,pos,r) if rule['style']=='bridge' else pos
        return tail(m,h,k-i)
def tag(rule):return f"{rule['style']}-{rule['i']}-{rule['method']}"

def grid(m,training,targets,k):
    for style in ('bridge','start'):
        tape=training[style]
        for i in (k-2,k-1,k):
            for family,methods in FAMILIES.items():
                for method in methods:
                    if style=='start' and method in ('state','repeat','bias','path','affine'):continue
                    yield family,fit(m,tape,targets[i+10-k],k,i,method,style)
def prepare(m,u,k):
    pts=(k-2,k-1,k)
    native=trace(m,u,10,pts)
    early=trace(m,u,k,pts,10-k)
    return {'bridge':native,'start':early},native[0],isolated(m,native[0][0])
def evaluate_rule(m,observed,first,rule,fix='clock'):
    i=rule['i'];style=rule['style'];anchor=first[i+10-rule['k']]
    return apply(m,prefix(observed[style],i),rule,anchor,fix)
def record(stats,k,phase):
    rows=[]
    for name,q in stats.items():
        assert q.shape[1:]==(T-1,4) and np.isfinite(q).all()
        for start,end in ((4,T-1),(0,T-1)):
            a,b,c,g=q[:,start:end].astype(float).mean((0,1))
            rows.append(dict(split=phase,k=k,method=name,start=start,end=end,windows=len(q),positions=len(q)*(end-start),
                             agree=100*a,accuracy=100*b,nll=c,kl=g))
    return rows
def baselines(m,obs,k):
    return {'teacher':m.exit(obs['bridge'][0][-1]),'native':m.exit(obs['bridge'][0][k]),'hstart':m.exit(obs['start'][0][k])}
def select(m,train,noise,val,k):
    tic=time.monotonic()
    t0,h,_=prepare(m,train,k)
    v0,z,first=prepare(m,val,k)
    original=m.trajectory(val,10)[0]
    verify={'native':max(error(a,b) for a,b in zip(z,original)),
            'first':max(error(x[:,0],y) for x,y in zip(z,first))}
    assert verify['native']<1e-5
    output=baselines(m,v0,k);family={};rules={}
    for typ,rule in grid(m,t0,h,k):
        key=tag(rule)
        assert key not in family
        family[key]=typ
        rules[key]=rule
        output[key]=m.exit(evaluate_rule(m,v0,first,rule))
    n0,nz,_=prepare(m,noise,k)
    fixed=fit(m,n0['bridge'],nz[8],k,k-2,'g05','bridge','noise')
    rules['noise']=fixed
    output['noise']=m.exit(evaluate_rule(m,v0,first,fixed))
    scores=matrix(m,output['teacher'],output,val,chunk=128)
    best={}
    for f in FAMILIES:
        candidates={key:score[:,4:,2].astype(float).mean() for key,score in scores.items() if family.get(key)==f}
        best[f]=min(candidates,key=candidates.get)
    strong={f:rules[key] for f,key in best.items()}
    for key,method in [('fixed','g05'),('control','ridge')]:
        strong[key]=rules[f'bridge-{k-2}-{method}']
    strong['joint']=rules[f'start-{k-2}-g05']
    strong['noise']=fixed
    # Compare against a calibration-centre-free deployment that cannot read any teacher state.
    for f in ('projection','compact','branches','fixed','joint'):
        y=Deploy(m,strong[f])(val)
        target=evaluate_rule(m,v0,first,strong[f])
        verify[f]=error(y,target)
        assert verify[f]<.002,verify
    meta=dict(best=best,families=family,selected={f:describe(rule) for f,rule in strong.items()},
              verify=verify,elapsed=time.monotonic()-tic)
    print('selection',k,best,verify,'elapsed',round(meta['elapsed'],2),flush=True)
    return strong,meta,scores
def evaluate(m,u,k,rules,bs=8):
    result={};diag=[]
    for j,part in enumerate(u.split(bs)):
        obs,z,first=prepare(m,part,k)
        output=baselines(m,obs,k)
        for label,rule in rules.items():
            output[label]=m.exit(evaluate_rule(m,obs,first,rule))
        for mode in ('all','keep'):
            output['fixed_'+mode]=m.exit(evaluate_rule(m,obs,first,rules['fixed'],mode))
        q=matrix(m,output['teacher'],output,part,chunk=128)
        for name,v in q.items():result.setdefault(name,[]).append(v)
        diag.append(dict(start=j*bs,n=len(part),first=max(error(a[:,0],b) for a,b in zip(z,first))))
    return {name:np.concatenate(seq,axis=0) for name,seq in result.items()},diag
def benchmark(m,u,k,rules,trials=7):
    calls={name:Deploy(m,rules[name]) for name in ('projection','compact','branches','fixed')}
    calls['native']=lambda v:tail(m,m.enter(v)[0],k)
    calls['teacher']=lambda v:tail(m,m.enter(v)[0],10)
    calls['hstart']=lambda v:tail(m,modified_input(m,v,10-k),k)
    rng=np.random.default_rng(515432+k);rows=[]
    for f in calls.values():f(u[:2])
    for trial in range(trials):
        w=u[rng.choice(len(u),2,replace=False)]
        for label in rng.permutation(list(calls)):
            label=str(label);f=calls[label]
            start=time.perf_counter_ns()
            v=f(w)
            mid=time.perf_counter_ns()
            # Full-vocabulary scoring of every active input row, without softmax.
            for chunk in m.exit(v[:,:-1]).flatten(0,1).split(128):t.argmax(m.unembed(chunk),-1)
            end=time.perf_counter_ns()
            rows.append(dict(k=k,trial=trial,method=label,B=2,T=T,hidden_ms=(mid-start)/1.e6,
                             total_ms=(end-start)/1.e6))
    return rows
def modified_input(m,u,r):
    x,_=m.enter(u);x=x.clone();x[:,0]=advance(m,x[:,0],r);return x

@t.inference_mode()
def run(dest,threads=3):
    t.set_num_threads(threads);t.set_num_interop_threads(1);t.backends.cuda.matmul.allow_tf32=False
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    env={k:md.version(k) for k in ('torch','numpy','pyarrow','safetensors','tokenizers','requests')}
    print('runtime',env,threads,flush=True)
    m=BaseLoop('2x10','cpu',check=True)
    assert (m.lead,m.core,m.L,m.tail)==(0,2,10,0)
    manifest=dict(runtime=env,threads=threads,T=T,fields=REPORT,model=REVISIONS['2x10'],
                 tokenizer_sha=sha(get('llama','tokenizer.json')),config_sha=sha(get('2x10','config.json')),
                 input={},diag={},corpora={},start=4,end=T-1,selection={},depths=DEPTHS,train_rows=16)
    train=t.tensor(tokens(m,'train',16,T))
    noise=t.tensor(tokens(m,'noise',16,T))
    val=t.tensor(tokens(m,'validation',6,T))
    manifest['calibration']={key:digest(x.numpy()) for key,x in [('train',train),('noise',noise)]}
    manifest['input']['validation']=dict(ids_sha=digest(val.numpy()),windows=len(val))
    test={}
    for key in ('train','validation','test','news'):
        manifest['corpora'][key]=sha(data(key))
        if key in ('test','news'):
            phase=key+'_extra';batch=sample(m,key,48,48)[phase];ids=batch['ids']
            test[phase]=t.tensor(ids)
            manifest['input'][phase]=dict(ids_sha=digest(ids),windows=len(ids),
                                          **{k:v.tolist() for k,v in batch.items() if k!='ids'})
    rows=[];timings=[]
    for k in DEPTHS:
        rules,selection,scores=select(m,train,noise,val,k)
        manifest['selection'][str(k)]=selection
        rows+=record(scores,k,'validation')
        np.savez_compressed(dest/f'validation-{k}.npz',**scores)
        for key,u in test.items():
            stats,diag=evaluate(m,u,k,rules)
            manifest['diag'][f'{key}-{k}']=diag
            rows+=record(stats,k,key)
            np.savez_compressed(dest/f'{key}-{k}.npz',**stats)
            print(key,k,[(key,round(float(z[:,4:,2].mean()),4),round(float(z[:,4:,3].mean()),4)) for key,z in stats.items()],
                  'elapsed',round(time.monotonic()-start,1),flush=True)
        timings+=benchmark(m,val,k,rules)
        write(timings,dest/'timings.csv')
        write(rows,dest/'scores.csv')
        manifest.update(elapsed=time.monotonic()-start,rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('done',len(rows),'elapsed',time.monotonic()-start,flush=True)
