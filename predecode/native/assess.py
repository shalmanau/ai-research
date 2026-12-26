"""Measure full-vocabulary diagnostics on external tasks in one forward pass per variant."""
from items import *
from ytext import *
def exit_pass(m,x,first,r,k):
    y=x.clone();y[:,0]=first[:,r]
    for j in range(k):y=m.step(y,None,j)
    return y
def scenarios(m,u,rs=(2,1),extra=None,extrap=True):
    z,a=m.trajectory(u);L=m.L
    yield 'full',m.exit(z[L])
    first,_=m.trajectory(u[:,:1],max(rs))
    x0=t.cat(first,1)
    for r in rs:
        k=L-r
        v=m.exit(z[k]);raw=z[k]
        yield f'raw-{r}',v
        if extrap:
            yield f'hcd-{r}',m.exit(raw+.75*(raw-z[1]))
            yield f'zcd-{r}',v+.75*(v-m.exit(z[1]))
            yield f'repeat-{r}',m.exit(raw+r*(raw-z[k-1]))
        pred=exit_pass(m,z[0],x0,r,k)
        yield f'pre-{r}',m.exit(pred)
        if extra is not None:
            yield from extra(m,z,r,k)
def padded(batch,dev):
    u=np.zeros((len(batch),max(len(q.sequence)-1 for q in batch)),dtype='int64')
    take=[];lab=[]
    for i,r in enumerate(batch):
        u[i,:len(r.sequence)-1]=r.sequence[:-1]
        take.extend(range(i*u.shape[1]+r.prefix-1,i*u.shape[1]+len(r.sequence)-1))
        lab+=r.sequence[r.prefix:]
    return tuple(t.as_tensor(y,dtype=t.long,device=dev) for y in (u,take,lab))
def read_positions(m,y,pool,block=128):
    estimate=[]
    assert next(iter(pool))=='full'
    for k in range(0,len(y),block):
        target=y[k:k+block];r=[]
        for i,h in enumerate(pool.values()):
            p=m.unembed(h[k:k+block])
            z=p.log_softmax(1);pred=p.argmax(1)
            if i==0:teacher=z;top=pred;prob=teacher.exp()
            loss=-z.gather(1,target[:,None])[:,0]
            kl=(prob*(teacher-z)).sum(1)
            r.append(t.stack([loss,pred==target,pred==top,kl],1))
        estimate.append(t.stack(r))
    return t.cat(estimate,dim=1).cpu().numpy()
def measure_batch(m,batch,**kw):
    u,take,lab=padded(batch,m.dev)
    if hasattr(kw.get('extra'),'set_batch'):kw['extra'].set_batch(batch,m.dev)
    pool={name:x.flatten(0,1).index_select(0,take) for name,x in scenarios(m,u,**kw)}
    stats=read_positions(m,lab,pool)
    assert np.isfinite(stats).all()
    bounds=np.cumsum([0]+[r.size for r in batch])
    assert bounds[-1]==stats.shape[1]
    chunks=[]
    for point,l,r in zip(batch,bounds[:-1],bounds[1:]):
        sub=stats[:,l:r].astype('d')
        totals=sub.sum(1)
        chunks.append(np.concatenate([totals,(sub[:,:,1].min(1)[:,None])],1))
    return list(pool),np.stack(chunks),stats
def save(output,samples,names,acc,token):
    measurements=np.concatenate(acc)
    positions=np.concatenate(token,axis=1)
    assert measurements.shape==(len(samples),len(names),5)
    assert positions.shape==(len(names),sum(q.size for q in samples),4)
    np.savez_compressed(output,metrics=measurements,token=positions,methods=names,
        index=[r.sample for r in samples],group=[r.cluster for r in samples],
        choice=[r.choice for r in samples],target=[r.label for r in samples],
        length=[r.size for r in samples],prefix=[r.prefix for r in samples],chars=[r.chars for r in samples],cut=[r.cut for r in samples])
@t.inference_mode()
def one_task(m,dest,key,n=None,offset=0,budget=2048,extra=None,rs=(2,1),extrap=True):
    maxlen=min(1024,2048)
    items=examples(m.tok,key,n,maxlen,offset)
    names=None;acc=[];samples=[];token=[];tic=time.monotonic();counter=0
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    file=dest/(key+'-'+str(offset)+'.npz')
    for j,batch in enumerate(chunks(items,budget)):
        methods,vals,stats=measure_batch(m,batch,rs=rs,extra=extra,extrap=extrap)
        if names is None:names=methods
        assert methods==names
        acc.append(vals);samples.extend(batch);token.append(stats)
        counter+=sum(len(s.sequence) for s in batch)
        if j==0 or (j+1)%25==0:
            print(m.tag,key,len(samples),counter,round(time.monotonic()-tic,1),flush=True)
    save(file,samples,names,acc,token)
    print(m.tag,key,'finished',len(samples),counter,round(time.monotonic()-tic,1),flush=True)
def run_tasks(dest,tag,tasks,dev='cpu',budget=2048,**kw):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=loopnet(tag,dev)
    for name,n in tasks:
        one_task(m,dest,name,n,budget=budget,**kw)
if __name__=='__main__':
    t.set_num_threads(1);run_tasks('reports/native/assess-smoke','lee',[('lambada',4),('easy',1)])
