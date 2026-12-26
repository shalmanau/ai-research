"""Depth, route and readout controls. All text is from public pinned corpora."""
import os
from pathlib import Path
ON_KAGGLE=Path('/kaggle/working').is_dir()
NT=int(os.getenv('PHASE_THREADS','3' if ON_KAGGLE else '1'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]=str(NT)
import csv,hashlib,itertools,json,math,sys,tempfile,time
import requests,numpy as np,pyarrow.parquet as pq,torch as t
from torch import nn
from torch.nn import functional as F
t.set_num_threads(NT)
t.set_num_interop_threads(1)
SMOKE=os.getenv('SMOKE','')
OUT=Path(os.getenv('PHASE_OUT','.' if ON_KAGGLE else 'results/ring/phase' + ('-smoke' if SMOKE else '')))
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path(tempfile.mkdtemp()) if ON_KAGGLE else Path('cache/phase')
CACHE.mkdir(exist_ok=True,parents=True)
STEPS=3 if SMOKE else 1000
TRAIN_ROWS=12
BLOCK=65
SEEDS=(173,821,1901)
TARGETS_PER_STEP=TRAIN_ROWS*BLOCK
PG='emozilla/pg19-test/resolve/c5e39bf32e33f9111323aa68d7d9000d22722035/data/test-00000-of-00001-29a571947c0b5ccc.parquet'
WIKI='Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet'
PGHASH='9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc'
WIKIHASH='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'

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

TARGET_SLICE=slice(128,384)

def corpora():
    if SMOKE and SMOKE!='real':
        g=t.Generator().manual_seed(249)
        rand=lambda n,width:t.randint(256,(n,width),generator=g,dtype=t.uint8)
        return rand(40,65),rand(5,513),{'pg':(rand(8,513),np.arange(8)//2),'wiki':(rand(8,513),np.arange(8))}
    pg=obtain(PG,PGHASH,['../../deeper/cache/book.parquet','cache/docs/book.parquet'],'pg.parquet')
    wiki=obtain(WIKI,WIKIHASH,['../cache/w2-test.parquet','cache/w2-test.parquet'],'wiki.parquet')
    rows=16 if not SMOKE else 1
    tr=[];te=[];docs=[];dev=[];dev_rng=np.random.default_rng(95265);rng=np.random.default_rng(116904)
    for i,b in enumerate(pq.ParquetFile(pg).iter_batches(batch_size=1,columns=['text'],use_threads=False)):
        data=np.frombuffer(b[0][0].as_py().encode(),dtype=np.uint8)
        if len(data)>24576:data=data[8192:-4096]
        if i<75:tr.append(data[:len(data)//65*65].reshape(-1,65))
        elif i<80:
            w=data[:len(data)//513*513].reshape(-1,513)
            pick=1 if SMOKE else min(len(w),64)
            assert pick>0
            dev.append(w[dev_rng.choice(len(w),pick,replace=False)])
        elif i>=80:
            w=data[:len(data)//513*513].reshape(-1,513)
            assert len(w)>=rows
            te.append(w[rng.choice(len(w),rows,replace=False)])
            docs.extend([i]*rows)
    assert i==99
    vv=[];selected=[]
    texts=pq.read_table(wiki,columns=['text'],use_threads=False).column(0).to_pylist()
    for i in rng.permutation(len(texts)):
        a=np.frombuffer(texts[i].encode(),dtype=np.uint8)
        if len(a)<513:continue
        start=rng.integers(len(a)-512)
        vv.append(a[start:start+513]);selected.append(int(i))
        if len(vv)==len(docs):break
    assert len(vv)==len(docs),(len(vv),len(docs))
    train=t.from_numpy(np.concatenate(tr))
    test={'pg':(t.from_numpy(np.concatenate(te)),np.array(docs)),'wiki':(t.from_numpy(np.stack(vv)),np.array(selected))}
    print('data',len(train),arrayhash(train),[(k,len(x),arrayhash(x)) for k,(x,d) in test.items()],flush=True)
    return train,t.from_numpy(np.concatenate(dev)),test

# The negative step -r merges both sides for the current target. Zero never adds input positions.
PROGRAMS={'orig':(1,2,4,8,16,-32),'r8':(1,2,4,-8),'r8deep':(1,2,4,0,0,0,0,-8),
          'r8post8':(1,2,4,-8,0,0,0,0),'r8d5':(1,2,4,0,-8),'r8d7':(1,2,4,0,0,0,-8)}
for a,b in itertools.combinations_with_replacement(range(5),2):
    sequence=[]
    for j in range(5):
        sequence.extend([0]*((a==j)+(b==j)))
        if j<4:sequence.append((1,2,4,-8)[j])
    PROGRAMS[f'z{a}{b}']=tuple(sequence)
assert len(PROGRAMS)==21 and PROGRAMS['z33']==(1,2,4,0,0,-8)
assert PROGRAMS['z44']==(1,2,4,-8,0,0)
TRAIN={'old6':'orig','tied4':'r8','tied6':'z33','tied8':'r8deep','late6':'z44','untied4':'r8'}
PROBES=('orig','r8','z00','z22','z33','z44','z04')
FIELDS=('acc','bpb')
PROBE_EPOCHS=1 if SMOKE else 4

def validate_routes():
    for name,q in PROGRAMS.items():
        radius=32 if name=='orig' else 8
        paths={0};merged=False
        for b in q:
            if b<0:
                assert not merged and b==-radius
                assert paths==set(range(radius))
                paths={-1-j for j in paths}|{radius-j for j in paths}
                merged=True
            elif not merged:paths|={b+j for j in paths}
            else:assert b==0
        assert merged and paths==set(range(-radius,radius+1))-{0}
        assert len(q)==len(PROGRAMS[name])

class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.tied=mode!='untied4'
        self.embed=nn.Embedding(256,64)
        self.norm=nn.LayerNorm(64)
        self.head=nn.Linear(64,256)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
                                  for _ in range(1 if self.tied else 4))
    def advance(self,h,op,index,train_shape):
        if op>0:
            a,b=h.chunk(2,-1)
            z=t.cat([a,b.roll(op,dims=1)],-1)
        elif op<0:
            a,b=h.chunk(2,-1)
            if train_shape:z=t.cat([a.roll(1,dims=1),b.roll(op,dims=1)],-1)
            else:z=t.cat([a[:,127:383],b[:,128-op:384-op]],-1)
        else:z=h
        return z+self.blocks[0 if self.tied else index](z)
    def loss(self,x):
        h=self.embed(x)
        for k,op in enumerate(PROGRAMS[TRAIN[self.mode]]):
            h=self.advance(h,op,k,True)
        logits=self.head(self.norm(h))
        loss=F.cross_entropy(logits.reshape(-1,256),x.flatten())
        return t.stack([loss]).mean()
    def features(self,x,names):
        # Shared prefixes give identical states at a fraction of the full recomputation.
        h={():self.embed(x)}
        def state(path):
            if path not in h:h[path]=self.advance(state(path[:-1]),path[-1],len(path)-1,False)
            return h[path]
        return {name:self.norm(state(PROGRAMS[name])) for name in names}

@t.no_grad()
def verify(net,names):
    x=t.randint(256,(2,513),generator=t.Generator().manual_seed(1512))
    got=net.features(x,names)
    worst=0.
    for name in names:
        radius=32 if name=='orig' else 8
        for center in (128,191,383):
            window=x[:,center-radius:center+radius+1].clone()
            def direct(v):
                h=net.embed(v)
                for k,op in enumerate(PROGRAMS[name]):
                    left,right=h.chunk(2,-1)
                    if op<0:
                        both=t.cat([left,right.roll(radius,dims=1)],-1).roll(1,dims=1)
                    else:both=t.cat([left,right.roll(op,dims=1)],-1)
                    h=both+net.blocks[0 if net.tied else k](both)
                return net.head(net.norm(h[:,radius]))
            out=direct(window)
            window[:,radius]=(window[:,radius]+7)%256
            assert t.equal(out,direct(window))
            actual=net.head(got[name][:,center-128])
            worst=max(worst,float((out-actual).abs().max()))
    assert worst<1e-4,worst
    return worst

def probes(net,dev,seed):
    # The five development books are excluded from encoder fitting and both evaluation corpora.
    x=collections.defaultdict(list)
    with t.no_grad():
        for chunk in dev.long().split(8):
            for name,h in net.features(chunk,PROBES).items():x[name].append(h.reshape(-1,64))
    x={k:t.cat(v) for k,v in x.items()}
    y=dev[:,TARGET_SLICE].reshape(-1).long()
    gen=t.Generator().manual_seed(53607+seed)
    schedule=[t.randperm(len(y),generator=gen) for _ in range(PROBE_EPOCHS)]
    transfer={};heads={}
    for name in PROBES:
        z=x[name]
        # Fit an affine adapter using paired activations of two depths. No target labels.
        with t.no_grad():
            a=z.double();b=x['orig'].double()
            ma=a.mean(0);mb=b.mean(0)
            a-=ma;b-=mb
            cov=a.T@a
            reg=1e-3*cov.diag().mean()
            matrix=t.linalg.solve(cov+reg*t.eye(64,dtype=t.float64),a.T@b)
            bias=mb-ma@matrix
            transfer[name]=(matrix.float(),bias.float())
        # Fresh 256-class affine classifiers, same optimization and sample order at every depth.
        head=nn.Linear(64,256)
        with t.no_grad():
            head.weight.zero_();head.bias.zero_()
        opt=t.optim.AdamW(head.parameters(),lr=.01,weight_decay=.01,foreach=True)
        for ep,permutation in enumerate(schedule):
            for g in opt.param_groups:g['lr']=.01*(1-.8*ep/max(1,PROBE_EPOCHS-1))
            for ix in permutation.split(512):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(head(z[ix]),y[ix])
                loss.backward();opt.step()
        heads[name]=head.eval()
    return transfer,heads

@t.no_grad()
def score(net,test,names,fitted):
    rows={}
    transfer,heads=fitted if fitted is not None else ({},{})
    for split,(x,groups) in test.items():
        stats=collections.defaultdict(list)
        for chunk in x.long().split(8):
            y=chunk[:,TARGET_SLICE]
            def record(name,q):
                hit=q.argmax(-1).eq(y).float().mean(1)
                bpb=F.cross_entropy(q.reshape(-1,256),y.reshape(-1),reduction='none').view_as(y).mean(1)/math.log(2)
                stats[name].append(t.stack([hit,bpb],dim=1))
            for name,h in net.features(chunk,names).items():
                record(name,net.head(h))
                if name in heads:
                    mat,bias=transfer[name]
                    record(name+'_affine',net.head(h@mat+bias))
                    record(name+'_probe',heads[name](h))
        rows[split]={name:t.cat(parts).numpy() for name,parts in stats.items()}
    return rows

def eval_names(mode,step):
    if mode=='old6':return list(PROGRAMS)
    if mode=='untied4' or step!=STEPS:return [TRAIN[mode]]
    return ['r8','r8d5','z00','z22','z33','z44','z04','r8d7','r8deep','r8post8','orig']

def run(train,dev,test,seed):
    key=f'phase-s{seed}'
    path=OUT/(key+'.json')
    if path.exists() and (OUT/(key+'.npz')).exists() and json.loads(path.read_text())['smoke']==SMOKE:return
    steps=[STEPS,STEPS+1,STEPS+2] if SMOKE else [1000,1400,1800]
    gen=t.Generator().manual_seed(seed+137)
    ix=t.stack([t.randint(len(train),(12,),generator=gen) for _ in range(max(steps))])
    batches=train[ix].long()
    arrays={s+'_docs':docs for s,(x,docs) in test.items()}
    weights={}
    summary=dict(seed=seed,smoke=SMOKE,steps=STEPS,torch=t.__version__,threads=NT,plans=PROGRAMS,
                 dev_sha=arrayhash(dev),dev_targets=len(dev)*256,evalsha={s:arrayhash(v) for s,(v,d) in test.items()},
                 training_sha={i:arrayhash(batches[:i].byte()) for i in steps},models={})
    print('seed',seed,'dev labels per probe',summary['dev_targets'],flush=True)
    for mode in TRAIN:
        t.manual_seed(seed)
        net=Net(mode)
        params=sum(p.numel() for p in net.parameters())
        opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.03,foreach=True)
        start=time.monotonic();running=0.
        schedule=steps if mode=='tied4' else steps[:1]
        for i,x in enumerate(batches[:schedule[-1]],1):
            net.train()
            for g in opt.param_groups:g['lr']=.004*min(i/40.,1.)
            opt.zero_grad(set_to_none=True)
            loss=net.loss(x);loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step();running+=float(loss.detach())
            if i%500==0 or i in schedule:
                print(seed,mode,i,'last_loss',float(loss.detach()),'seconds',round(time.monotonic()-start,1),flush=True)
            if i not in schedule:continue
            label=f'{mode}-{i}'
            weights[label]={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            net.eval()
            names=eval_names(mode,i)
            discrepancy=verify(net,names)
            fitted=probes(net,dev,seed) if mode=='old6' else None
            if fitted:
                weights['adapters']=fitted[0]
                weights['heads']={name:h.state_dict() for name,h in fitted[1].items()}
            y=score(net,test,names,fitted)
            rec=dict(mode=mode,params=params,step=i,schedule=TRAIN[mode],depth=len(PROGRAMS[TRAIN[mode]]),
                     direct_delta=discrepancy,eval={})
            for split,vals in y.items():
                rec['eval'][split]={}
                for name,v in vals.items():
                    assert np.isfinite(v).all() and v.shape==(len(test[split][0]),2)
                    arrays[f'{label}_{split}_{name}']=v
                    rec['eval'][split][name]=v.mean(0).tolist()
                print('score',label,split,'native',rec['eval'][split][TRAIN[mode]],'routes',len(vals),flush=True)
            summary['models'][label]=rec
    t.save(weights,OUT/(key+'.pt'))
    np.savez_compressed(OUT/(key+'.npz'),**arrays)
    path.write_text(json.dumps(summary,indent=2))

def save(rows,name):
    if not rows:return
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def summarize():
    rows=[];data=collections.defaultdict(list)
    for p in sorted(OUT.glob('phase-s*.json')):
        r=json.loads(p.read_text())
        for label,info in r['models'].items():
            for split,items in info['eval'].items():
                for route,metrics in items.items():
                    fields={k:info[k] for k in ('mode','params','step','schedule','depth','direct_delta')}
                    rows.append(dict(seed=r['seed'],label=label,split=split,route=route,acc=100*metrics[0],bpb=metrics[1],**fields))
                    data[label,split,route].append(metrics)
    means=[]
    for (label,split,route),group in sorted(data.items()):
        avg=np.mean(group,axis=0)
        means.append(dict(label=label,split=split,route=route,seeds=len(group),acc=100*avg[0],bpb=avg[1]))
    save(rows,'phase_runs.csv');save(means,'phase_means.csv')
    print('summary',len(rows),'model-level comparisons and',len(means),'means',flush=True)

if __name__=='__main__':
    import collections
    validate_routes()
    if len(sys.argv)>1 and sys.argv[1]=='summary':summarize()
    else:
        train,dev,test=corpora()
        print('torch',t.__version__,'threads',NT,'smoke',SMOKE,flush=True)
        for seed in (SEEDS[:1] if SMOKE else SEEDS):
            run(train,dev,test,seed)
            summarize()
