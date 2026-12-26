"""One-file CPU experiment. Equal labelled PG-19 bytes across lengths and schedules."""
import os
from pathlib import Path
ON_KAGGLE=Path('/kaggle/working').is_dir()
NT=int(os.getenv('SCALE_THREADS','3' if ON_KAGGLE else '1'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]=str(NT)
import csv,hashlib,itertools,json,math,sys,tempfile,time
import requests,numpy as np,pyarrow.parquet as pq,torch as t
from torch import nn
from torch.nn import functional as F
t.set_num_threads(NT)
t.set_num_interop_threads(1)
SMOKE=os.getenv('SMOKE','')
OUT=Path(os.getenv('SCALE_OUT','.' if ON_KAGGLE else 'results/ring/scale' + ('-smoke' if SMOKE else '')))
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path(tempfile.mkdtemp()) if ON_KAGGLE else Path('cache/scale')
CACHE.mkdir(exist_ok=True,parents=True)
STEPS=3 if SMOKE else 1000
TRAIN_ROWS=3
BLOCK=256
SEEDS=(173,821)
TARGETS_PER_STEP=TRAIN_ROWS*BLOCK
PG='emozilla/pg19-test/resolve/c5e39bf32e33f9111323aa68d7d9000d22722035/data/test-00000-of-00001-29a571947c0b5ccc.parquet'
AG='fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet'
PGHASH='9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc'
AGHASH='71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for v in iter(lambda:f.read(2**20),b''):
            h.update(v)
    return h.hexdigest()

def arrayhash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()

def obtain(url,digest,local,stem):
    path=CACHE/stem
    if not ON_KAGGLE:
        for p in local:
            if Path(p).is_file() and sha(p)==digest:
                return Path(p)
    if path.exists() and sha(path)==digest:return path
    for attempt in range(5):
        try:
            with requests.get('https://huggingface.co/datasets/'+url,stream=True,timeout=90) as r:
                r.raise_for_status()
                with path.open('wb') as f:
                    for part in r.iter_content(2**20):
                        f.write(part)
            if sha(path)!=digest:raise ValueError('wrong corpus digest')
            return path
        except Exception:
            if attempt==4:raise
            time.sleep(2+attempt)
    raise RuntimeError(url)

def corpora():
    if SMOKE and SMOKE!='real':
        g=t.Generator().manual_seed(249)
        rand=lambda n:t.randint(256,(n,BLOCK+1),generator=g,dtype=t.uint8)
        return rand(40),{'pg':(rand(8),np.arange(8)//2),'news':(rand(8),np.arange(8))}
    pg=obtain(PG,PGHASH,['../../deeper/cache/book.parquet','cache/docs/book.parquet'],'pg.parquet')
    ag=obtain(AG,AGHASH,['../cache/w2-news.parquet','cache/w2-news.parquet'],'news.parquet')
    rows=32 if not SMOKE else 1
    tr=[];te=[];docs=[];rng=np.random.default_rng(59912)
    for i,b in enumerate(pq.ParquetFile(pg).iter_batches(batch_size=1,columns=['text'],use_threads=False)):
        data=np.frombuffer(b[0][0].as_py().encode(),dtype=np.uint8)
        if len(data)>24576:data=data[8192:-4096]
        w=data[:len(data)//(BLOCK+1)*(BLOCK+1)].reshape(-1,BLOCK+1)
        if i<75:tr.append(w)
        elif i>=80:
            assert len(w)>=rows,(i,len(w))
            te.append(w[rng.choice(len(w),rows,replace=False)])
            docs.extend([i]*rows)
    assert i==99
    news=[];selected=[]
    texts=pq.read_table(ag,columns=['text'],use_threads=False).column(0).to_pylist()
    for i in rng.permutation(len(texts)):
        a=np.frombuffer(texts[i].encode(),dtype=np.uint8)
        if len(a)<BLOCK+1:continue
        start=rng.integers(len(a)-BLOCK)
        news.append(a[start:start+BLOCK+1]);selected.append(int(i))
        if len(news)==len(docs):break
    assert len(news)==len(docs),(len(news),len(docs))
    train=t.from_numpy(np.concatenate(tr))
    test={'pg':(t.from_numpy(np.concatenate(te)),np.array(docs)),'news':(t.from_numpy(np.stack(news)),np.array(selected))}
    print('data',len(train),arrayhash(train),[(k,len(x),arrayhash(x)) for k,(x,d) in test.items()],flush=True)
    return train,test

def shifts(L,order):
    seq=[2**i for i in range(L)]
    modes={'asc':seq,'desc':seq[::-1],'early':[1]+seq[:0:-1],'late':seq[1:]+[1]}
    steps=modes[order]
    paths=[0]
    for b in steps:paths+= [x+b for x in paths]
    assert sorted(paths)==list(range(1<<L))
    return steps

def cut(rows,L):
    gap=1<<L
    # A row supplies exactly 256 target bytes, all lengths in identical order.
    # The last input in a subwindow is context only, shared with the next block.
    return rows.unfold(1,gap+1,gap).reshape(-1,gap+1)

class Stage(nn.Module):
    def __init__(self,width,b):
        super().__init__()
        self.b=b
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x):
        a,b=x.chunk(2,-1)
        y=t.cat((a,b.roll(self.b,dims=1)),dim=-1)
        return y+self.ff(y)

class Net(nn.Module):
    def __init__(self,L,D,order):
        super().__init__()
        self.N=(1<<L)+1
        self.tok=nn.Embedding(256,D)
        self.pos=nn.Parameter(t.randn(self.N,D)*.04)
        self.stages=nn.Sequential(*(Stage(D,b) for b in shifts(L,order)))
        self.last=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,256))
    def forward(self,x):
        z=self.stages(self.tok(x)+self.pos)
        return self.last(z.roll(1,dims=1))

@t.inference_mode()
def check(net):
    # Every position, direct perturbation. A changed target cannot affect its own output row.
    n=net.N
    x=t.arange(n)[None].remainder(251)
    ref=net(x.expand(16,-1)) # same batch shape for exact numerical reproducibility
    for cols in t.arange(n).split(16):
        z=x.expand(16,-1).clone()
        r=t.arange(len(cols))
        z[r,cols]+=1
        out=net(z)
        assert t.equal(out[r,cols],ref[r,cols])
    return 0.

@t.inference_mode()
def evaluate(net,x,docs,L):
    ys=[];ls=[];t0=time.monotonic()
    for chunk in x.long().split(8):
        batch=cut(chunk,L)
        targets=batch[:,:-1].reshape(-1,BLOCK)
        assert t.equal(chunk[:,:-1],targets)
        logits=net(batch)[:,:-1].reshape(-1,256)
        hits=logits.argmax(-1).view(-1,BLOCK).eq(targets)
        loss=F.cross_entropy(logits,targets.flatten(),reduction='none').view(-1,BLOCK)/math.log(2)
        ys.append(hits);ls.append(loss)
    acc=t.cat(ys).float().numpy()
    loss=t.cat(ls).numpy()
    assert np.isfinite(loss).all()
    # Interior positions shared by every tested length, at least three bytes on each side.
    keep=np.isin(np.arange(BLOCK)%16,np.arange(3,14))
    v=np.stack([acc.mean(1),loss.mean(1),acc[:,keep].mean(1),loss[:,keep].mean(1)],1)
    return v,dict(seconds=time.monotonic()-t0,groups=int(len(np.unique(docs))),n=int(loss.size),ninner=int(keep.sum()*len(x)),
                  acc=float(v[:,0].mean()),bpb=float(v[:,1].mean()),inner_acc=float(v[:,2].mean()),inner_bpb=float(v[:,3].mean()))

def write_rows(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def run(train,test,L,D,seed,order):
    key=f'scale-L{L}-D{D}-s{seed}-{order}'
    rec=OUT/(key+'.json')
    if rec.exists() and (OUT/(key+'.npz')).exists():
        old=json.loads(rec.read_text())
        if old['steps']==STEPS and old['smoke']==SMOKE:return
    t.manual_seed(seed)
    net=Net(L,D,order)
    params=sum(p.numel() for p in net.parameters())
    gen=t.Generator().manual_seed(seed+913)
    ix=t.randint(len(train),(STEPS,TRAIN_ROWS),generator=gen)
    raw=train[ix]
    targetsha=arrayhash(raw[:,:,:-1])
    batches=cut(raw.flatten(0,1),L).reshape(STEPS,-1,net.N)
    assert t.equal(raw[:,:,:-1].reshape(-1),batches[:,:,:-1].reshape(-1))
    lr=.004*math.sqrt(64/D)
    opt=t.optim.AdamW(net.parameters(),lr=lr,weight_decay=.03,foreach=True)
    start=time.monotonic()
    history=[];running=0.
    print('start',key,'steps',STEPS,'params',params,flush=True)
    for i,x in enumerate(batches.long(),1):
        for g in opt.param_groups:g['lr']=lr*min(i/40.,1.)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(x)[:,:-1].reshape(-1,256),x[:,:-1].flatten())
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        running+=float(loss.detach())
        if i%250==0 or i==STEPS:
            history.append((i,running/(i%250 or 250)/math.log(2),time.monotonic()-start))
            running=0.
            print(key,'step',history[-1],flush=True)
    trainseconds=time.monotonic()-start
    net.eval()
    delta=check(net)
    t.save(net.state_dict(),OUT/(key+'.pt'))
    result=dict(key=key,L=L,D=D,seed=seed,order=order,N=net.N,steps=STEPS,params=params,
                n_targets=STEPS*TARGETS_PER_STEP,targetsha=targetsha,training_seconds=trainseconds,
                history=history,smoke=SMOKE,torch=t.__version__,threads=NT,own_logit_delta=delta,eval={})
    arrays={}
    for split,(x,docs) in test.items():
        v,stats=evaluate(net,x,docs,L);stats['sha']=arrayhash(x)
        arrays[split]=v;arrays[split+'_docs']=docs
        result['eval'][split]=stats
        print('score',key,split,round(stats['acc'],5),round(stats['bpb'],5),flush=True)
    np.savez_compressed(OUT/(key+'.npz'),**arrays)
    rec.write_text(json.dumps(result,indent=2))

def summarize():
    rows=[];index={}
    for path in sorted(OUT.glob('scale-L*.json')):
        r=json.loads(path.read_text())
        index[r['L'],r['D'],r['seed'],r['order']]=r
        for split,s in r['eval'].items():
            meta={k:r[k] for k in ('key','L','N','D','order','seed','params','steps','n_targets','targetsha','training_seconds','own_logit_delta')}
            rows.append(dict(**meta,split=split,**s))
    write_rows(OUT/'scale_runs.csv',rows)
    contrasts=[];rng=np.random.default_rng(19824)
    for L,D in sorted({(x[0],x[1]) for x in index}):
        for a,b in [('asc','desc'),('asc','late'),('early','desc'),('asc','early'),('late','desc')]:
            seeds=[s for s in SEEDS if all((L,D,s,z) in index for z in (a,b))]
            if not seeds:continue
            for split in ('pg','news'):
                av=[]
                for name in (a,b):
                    group=[]
                    for s in seeds:
                        info=index[L,D,s,name]
                        assert len({v['targetsha'] for v in index.values() if v['seed']==s})==1
                        assert len({v['eval'][split]['sha'] for v in index.values()})==1
                        assert info['params']==index[L,D,s,a]['params']
                        with np.load(OUT/(info['key']+'.npz')) as z:
                            docs=z[split+'_docs'];v=z[split].astype(float)
                        if split=='pg':v=np.stack([v[docs==j].mean(0) for j in np.unique(docs)])
                        group.append(v)
                    av.append(np.stack(group).mean(0))
                diff=av[0]-av[1]
                # Shared book or held-out news-row bootstrap, conditional on the trained seeds.
                boot=[]
                for k in range(20):
                    ix=rng.integers(len(diff),size=(250,len(diff)))
                    boot.append(diff[ix].mean(1))
                lo,hi=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)
                c=dict(split=split,L=L,N=2**L+1,D=D,left=a,right=b,seeds=' '.join(map(str,seeds)),groups=len(diff))
                for j,q in enumerate(('acc','bpb','inner_acc','inner_bpb')):
                    unit=100. if 'acc' in q else 1.
                    c[q+'_left']=unit*av[0][:,j].mean();c[q+'_right']=unit*av[1][:,j].mean()
                    c['delta_'+q]=unit*diff[:,j].mean();c[q+'_low']=unit*lo[j];c[q+'_high']=unit*hi[j]
                contrasts.append(c)
    write_rows(OUT/'scale_contrasts.csv',contrasts)
    print('summary',len(index),'runs',len(contrasts),'contrasts',flush=True)

def jobs():
    # Keep the primary length series first. No outcome-dependent changes in the job list.
    for seed in SEEDS:
        for L in (4,8,6,5,7):
            for mode in ('asc','desc'):
                yield L,64,seed,mode
    for L in (4,6,8):
        for mode in ('early','late'):
            yield L,64,SEEDS[0],mode
    for D in (32,128):
        for L in (4,8):
            for mode in ('asc','desc'):
                yield L,D,SEEDS[0],mode

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':
        summarize()
    else:
        print('versions',t.__version__,np.__version__,'threads',NT,'smoke',SMOKE,flush=True)
        train,test=corpora()
        print('training bytes per model',STEPS*TARGETS_PER_STEP,flush=True)
        plan=list(jobs())
        if SMOKE:plan=[plan[j] for j in (0,1,2,3,20,21,30)]
        for j,experiment in enumerate(plan):
            run(train,test,*experiment)
        summarize()
