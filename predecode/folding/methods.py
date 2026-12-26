"""Model compression by isolated block substitution. No gradients or gold labels."""
from calibration_trace import *
import regress as reg
from performance import compare_logits,last
from dataclasses import dataclass,asdict
import csv,gc,json
@dataclass(frozen=True)
class Spec:
    mode:str='linear'
    passing:str='teacher'
    alpha:float=.05
    exclude:int=0
    gain:float=1.
    def key(self):
        return f'{self.mode}-{self.passing}-{self.alpha:g}-{self.exclude}-{self.gain:g}'
def mask(L,k=None,style='spaced'):
    k=L//3 if k is None else k
    if style=='spaced':
        assert 2*k<L
        skip=[(L-2*k)//2+2*i for i in range(k)]
    elif style=='gap':skip=list(range((L-k)//2,(L-k)//2+k))
    else:raise KeyError(style)
    assert min(skip)>0 and max(skip)<L-1 and len(set(skip))==k
    return tuple(skip)
def calc(x,y):
    # Per-position relative error has equal weight regardless of residual norm.
    return float((reg.rms(x-y)/reg.rms(y)).mean())
def normdist(x,y):return float((x-y).norm()/y.norm())
def sync(m):
    if 'cuda' in m.dev:t.cuda.synchronize(m.dev)
@t.inference_mode()
def learn(m,root,skip,spec,n,bs=8):
    if spec.mode in ('delete','native'):return {},[]
    get=lambda i:load(root,i,n,m.dev)
    def push(x,l,h,prev):
        for j in range(l,h):
            prev=x
            x=t.cat([block(m,b,j) for b in x.split(bs)])
        return x,prev
    maps={};depth=[]
    assert not spec.exclude or spec.passing!='teacher'
    for k,j in enumerate(skip):
        truth=get(j+1)
        if k==0 or spec.passing=='teacher':
            x=get(j);prev=get(j-1)
        else:
            x,prev=push(x,skip[k-1]+1,j,prev)
        if spec.passing=='shift':
            target=t.cat([block(m,b,j) for b in x.split(bs)])
        elif spec.passing in ('teacher','student'):target=truth
        elif spec.passing=='delta':target=x+(truth-get(j))
        elif spec.passing=='half':target=truth+.5*(x-get(j))
        elif spec.passing=='partial':
            target=.5*(truth+t.cat([block(m,b,j) for b in x.split(bs)]))
        else:raise KeyError(spec.passing)
        model,pred,info=reg.fit(x,prev,target,spec.mode,spec.alpha,spec.exclude)
        maps[j]=model
        fit_val=reg.forward(x,prev,model,spec.mode)
        xnext=x+pred*spec.gain
        to_num=lambda w:float(w) if w is not None else None
        depth.append(dict(j=j,inputs=n,raw=calc(x,truth),error=calc(xnext,truth),within=calc(fit_val,truth),
            norm=normdist(xnext,truth),maxH=to_num(info['maxH']),traceH=to_num(info['trH']),lam=to_num(info['lam'])))
        prev=x;x=xnext
    return maps,depth
@t.inference_mode()
def predict(m,ids,skip,spec,maps,bs=8,start=None,stop=None):
    outputs=[]
    for b in range(0,len(ids),bs):
        u=ids[b:b+bs]
        if start is None:
            x=m.E[u].float();prev=None;begin=0
        else:
            x,prev,begin=start
            x=x[b:b+bs];prev=prev[b:b+bs]
        for j in range(begin,m.L if stop is None else stop):
            h=x
            if j in skip and spec.mode!='native':
                if spec.mode!='delete':
                    x=reg.forward(x,prev,maps[j],spec.mode)
                    if spec.gain!=1:x=h+(x-h)*spec.gain
            else:
                x=block(m,x,j)
            prev=h
        outputs.append(last(m,x) if stop is None else x)
    return t.cat(outputs)
def prefix(m,ids,j,bs=8):
    x=predict(m,ids,(),Spec('native'),{},bs,stop=j-1)
    return t.cat([block(m,b,j-1) for b in x.split(bs)]),x,j
def compare(m,y,gold,truth,chunk=128):
    return compare_logits(m,{'native':gold,'predicted':y},truth,chunk)
def dims(m,skip,spec,maps,T=128):
    # Multiply-accumulates from trainable matrix multiplications, plus attention scores and values.
    def cost(i):
        base=f'layers.{i}.'
        return sum(x.numel() for k,x in m.w.items() if k.startswith(base) and x.ndim==2)
    orig=sum(cost(i) for i in range(m.L))
    saved=0 if spec.mode=='native' else sum(cost(i) for i in skip)
    cost_att=(m.H*m.d)*(T+1)
    saved_blocks=0 if spec.mode=='native' else len(skip)
    param=sum(z.numel() for r in maps.values() for z in r.values())
    mat=sum(z.numel() for r in maps.values() for k,z in r.items() if k=='W')
    if spec.mode=='causal':mat+=len(skip)*T*m.E.shape[1]
    now=orig-saved+mat
    full=orig+cost_att*m.L
    return dict(blocks=m.L-saved_blocks,params_saved=saved-param,params_new=param,
           proj_fraction=now/orig,mac_fraction=(now+(m.L-saved_blocks)*cost_att)/full,
           mac_with_vocab=(now+(m.L-saved_blocks)*cost_att+m.head.numel())/(full+m.head.numel()))
def table(file,rows):
    with open(file,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def trial(out,tag,calsize,ncal,query,skip,specs,m=None,bs=8,off=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    reader.dtype=t.float32
    if not m:m=reader.Decoder(tag,'cuda' if t.cuda.is_available() else 'cpu')
    q=storage(tag,'wiki',calsize,off)
    if not (q/'inputs.sha256').exists() or any(not (q/f'{k+r}.npy').exists() for k in skip for r in (-1,0,1)):
        q=trace(m,'wiki',calsize,off,bs=bs,keep=sorted({k+r for k in skip for r in (-1,0,1)}))
    assert ncal<=calsize
    precomp={};t0=time.monotonic();table_rows=[];int_rows=[]
    for split,nt in query:
        ids=encoded(m,split,nt)
        with t.inference_mode():
            pre=prefix(m,ids,skip[0],bs=bs)
            gold=predict(m,ids,skip,Spec('native'),{},bs=bs,start=pre)
            precomp[split]=(ids,pre,gold)
        print(tag,split,nt,'checksum',hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),round(time.monotonic()-t0,1),flush=True)
    for spec in specs:
        sync(m);started=time.monotonic()
        maps,details=learn(m,q,skip,spec,ncal,bs=bs)
        sync(m);cost=time.monotonic()-started
        for split,(ids,pre,gold) in precomp.items():
            tic=time.monotonic()
            y=predict(m,ids,skip,spec,maps,bs=bs,start=pre) if spec.mode!='native' else gold
            sync(m);tim=time.monotonic()-tic
            assert t.isfinite(y).all(),spec
            r=compare(m,y,gold,ids)
            R=r['predicted']
            assert np.isfinite(R).all()
            a,b,c,d=R.astype('d').mean((0,1))
            measure=dict(model=tag,skip='.'.join(map(str,skip)),ncal=ncal,off=off,split=split,positions=R.shape[0]*R.shape[1],key=spec.key(),
                   **asdict(spec),agree=100*a,accuracy=100*b,nll=c,kl=d,ppl=np.exp(c),**dims(m,skip,spec,maps),learn_s=cost,suffix_s=tim)
            np.savez_compressed(out/(split+'-'+spec.key()+'.npz'),**r)
            table_rows.append(measure);table(out/'summary.csv',table_rows)
            print(tag,split,spec.key(),'nll/ppl/acc/kl',np.round([c,np.exp(c),100*b,d],5).tolist(),'cal',round(cost,1),'suffix',round(tim,1),'total',round(time.monotonic()-t0,1),flush=True)
        for rec in details:int_rows.append(dict(model=tag,spec=spec.key(),**rec))
        if int_rows:table(out/'depth.csv',int_rows)
        del maps;gc.collect()
    return table_rows
def first():
    return [Spec('native'),Spec('delete'),Spec('diagonal',alpha=.0),
            Spec('linear',alpha=.01),Spec('rms'),Spec('history'),Spec('linear','student',.05),
            Spec('rms','student',.05,0),Spec('rms','student',.05,1),Spec('rms','student',.05,128),
            Spec('history','student',.05,128),Spec('rms','shift'),Spec('rms','delta',.05,128),Spec('rms','half'),Spec('rms','partial')]
if __name__=='__main__':
    trial('reports/fold/dev135','raw',48,16,[('valid',8)],mask(30),first())
