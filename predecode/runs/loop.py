"""Shared recurrent FFN, readout before and after the trained depth on held-out text."""
import os
from pathlib import Path
ON_KAGGLE=Path('/kaggle/working').is_dir()
NT=int(os.getenv('LOOP_THREADS','3' if ON_KAGGLE else '1'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]=str(NT)
import csv,hashlib,itertools,json,math,sys,tempfile,time
import requests,numpy as np,pyarrow.parquet as pq,torch as t
from torch import nn
from torch.nn import functional as F
t.set_num_threads(NT)
t.set_num_interop_threads(1)
SMOKE=os.getenv('SMOKE','')
OUT=Path(os.getenv('LOOP_OUT','.' if ON_KAGGLE else 'results/ring/loop' + ('-smoke' if SMOKE else '')))
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path(tempfile.mkdtemp()) if ON_KAGGLE else Path('cache/loop')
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

MODES=('tied','wide','small','multidepth')
HEADS=('r8','r16','r32','r64','r128','r8_d6','r16_d6','r32_d7','r32_d8')
FIELDS=('acc','bpb','changed','helped','hurt','tv','margin','prefix','fusion','scale','invsd')
TARGET_SLICE=slice(128,384)

def corpora():
    if SMOKE and SMOKE!='real':
        g=t.Generator().manual_seed(249)
        rand=lambda n,width:t.randint(256,(n,width),generator=g,dtype=t.uint8)
        return rand(40,65),{'pg':(rand(8,513),np.arange(8)//2),'wiki':(rand(8,513),np.arange(8))}
    pg=obtain(PG,PGHASH,['../../deeper/cache/book.parquet','cache/docs/book.parquet'],'pg.parquet')
    wiki=obtain(WIKI,WIKIHASH,['../cache/w2-test.parquet','cache/w2-test.parquet'],'wiki.parquet')
    rows=16 if not SMOKE else 1
    tr=[];te=[];docs=[];rng=np.random.default_rng(116904)
    for i,b in enumerate(pq.ParquetFile(pg).iter_batches(batch_size=1,columns=['text'],use_threads=False)):
        data=np.frombuffer(b[0][0].as_py().encode(),dtype=np.uint8)
        if len(data)>24576:data=data[8192:-4096]
        if i<75:tr.append(data[:len(data)//65*65].reshape(-1,65))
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
    return train,test

class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.tied=mode in ('tied','multidepth')
        d,h=(36,70) if mode=='small' else (64,128)
        self.D=d
        self.embed=nn.Embedding(256,d)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,256)
        self.blocks=nn.ModuleList(nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.GELU(),nn.Linear(h,d))
                                  for _ in range(1 if self.tied else 6))
    def transition(self,h,s,level):
        a,b=h.chunk(2,-1)
        z=t.cat([a,b.roll(s,dims=1)],-1) if s else h
        return z+self.blocks[0 if self.tied else min(level,4)](z)
    def finish(self,p):
        body=self.blocks[-1](p)
        u=p+body
        return self.head(self.norm(u)),body
    def read(self,h,radius,full=False):
        a,b=h.chunk(2,-1)
        if full:return t.cat([a.roll(1,dims=1),b.roll(-radius,dims=1)],-1)
        return t.cat([a[:,127:383],b[:,128+radius:384+radius]],-1)
    def loss(self,x):
        h=self.embed(x)
        losses=[]
        for k in range(5):
            h=self.transition(h,1<<k,k)
            if k==4 or (self.mode=='multidepth' and k in (2,3)):
                logits=self.finish(self.read(h,2<<k,True))[0]
                losses.append(F.cross_entropy(logits.reshape(-1,256),x.flatten()))
        return t.stack(losses).mean()
    def features(self,x):
        h=self.embed(x)
        out={}
        for k in range(7):
            h=self.transition(h,1<<k,k)
            if k<2:continue
            radius=2<<k
            out[f'r{radius}']=self.read(h,radius)
            # Same number of FFN invocations as the chosen comparison, no extra input positions.
            if k in (2,3):
                u=h
                for extra in range(k+1,5):u=self.transition(u,0,extra)
                out[f'r{radius}_d6']=self.read(u,radius)
            if k==4:
                u=h
                for extra in (5,6):
                    u=self.transition(u,0,extra)
                    out[f'r32_d{extra+2}']=self.read(u,32)
        assert set(out)==set(HEADS)
        return out

@t.inference_mode()
def verify(net):
    # Compare batched rolling computation with direct treatment of individual windows.
    g=t.Generator().manual_seed(595)
    x=t.randint(256,(2,513),generator=g)
    p=net.features(x)
    columns=t.arange(128,384)
    maximum=0.
    for name in HEADS:
        radius=int(name.split('_')[0][1:])
        depth=int(name.split('_d')[1]) if '_d' in name else radius.bit_length()
        plan=[1<<i for i in range(radius.bit_length()-1)]
        plan+=[0]*(depth-1-len(plan))
        assert len(plan)==depth-1 and sum(plan)==radius-1
        direct=net.finish(p[name])[0]
        for j in (128,154,289,383):
            window=x[:,j-radius:j+radius+1].clone()
            # At the window center j the two input halves cannot depend on the target.
            def independent(inp):
                h=net.embed(inp)
                for k,shift in enumerate(plan):
                    a,b=h.chunk(2,-1)
                    z=t.cat([a,b.roll(shift,dims=1)],-1)
                    h=z+net.blocks[0 if net.tied else min(k,4)](z)
                a,b=h.chunk(2,-1)
                merged=t.cat([a,b.roll(radius,dims=1)],-1)
                q=net.finish(merged)[0]
                return q[:,radius-1]
            z=independent(window)
            window[:,radius]=(window[:,radius]+5)%256
            assert t.equal(z,independent(window))
            maximum=max(maximum,float((z-direct[:,j-128]).abs().max()))
        # Trace all routes, not only the numerical checks.
        offsets={0}
        for s in plan:offsets|={j+s for j in offsets}
        assert offsets==set(range(radius))
        seen={-1-k for k in offsets}|{radius-k for k in offsets}
        assert seen==set(range(-radius,radius+1))-{0}
    assert maximum<1e-4,maximum
    return maximum

@t.inference_mode()
def metrics(net,raw):
    x=raw.long()
    y=x[:,TARGET_SLICE].reshape(-1)
    ix=t.arange(len(y))
    features=net.features(x)
    base=features['r32'].reshape(-1,net.D)
    ref,base_ff=net.finish(base)
    ref_choice=ref.argmax(-1)
    ref_hit=ref_choice==y
    alt=ref.clone()
    alt[ix,y]=-t.inf
    rival=alt.argmax(-1)
    def margin(logits):return logits[ix,y]-logits[ix,rival]
    ref_margin=margin(ref)
    ref_probs=ref.softmax(-1)
    def invsd(x):return (x.var(-1,unbiased=False)+net.norm.eps).rsqrt()
    ref_scale=invsd(base+base_ff)
    v=(net.head.weight[y]-net.head.weight[rival])*net.norm.weight
    v=v-v.mean(-1,keepdim=True)
    ref_raw=(v*(base+base_ff)).sum(-1)
    stats=[]
    worst=0.
    for name in HEADS:
        p=features[name].reshape(-1,net.D)
        logits,ff=net.finish(p)
        inv=invsd(p+ff)
        pre=(v*(p-base)).sum(-1)*inv
        fused=(v*(ff-base_ff)).sum(-1)*inv
        norm=ref_raw*(inv-ref_scale)
        delta=margin(logits)-ref_margin
        worst=max(worst,float((delta-pre-fused-norm).abs().max()))
        pick=logits.argmax(-1)
        hit=pick==y
        loss=F.cross_entropy(logits,y,reduction='none')/math.log(2)
        tv=.5*(logits.softmax(-1)-ref_probs).abs().sum(-1)
        fields=(hit,loss,pick!=ref_choice,hit&~ref_hit,~hit&ref_hit,tv,delta,pre,fused,norm,inv)
        vals=t.stack([a.float().view(len(x),256).mean(1) for a in fields],1)
        stats.append(vals)
    assert worst<1e-4,worst
    return t.stack(stats,1).numpy(),worst

def train_one(train,test,mode,seed):
    key=f'loop-{mode}-s{seed}'
    rec=OUT/(key+'.json')
    if rec.exists() and (OUT/(key+'.npz')).exists():
        old=json.loads(rec.read_text())
        if old['steps']==STEPS and old['smoke']==SMOKE:return
    t.manual_seed(seed)
    net=Network(mode)
    params=sum(p.numel() for p in net.parameters())
    gen=t.Generator().manual_seed(seed+137)
    ix=t.stack([t.randint(len(train),(TRAIN_ROWS,),generator=gen) for _ in range(STEPS)])
    batches=train[ix].long()
    targetsha=arrayhash(batches.byte())
    lr=.004
    opt=t.optim.AdamW(net.parameters(),lr=lr,weight_decay=.03,foreach=True)
    start=time.monotonic()
    history=[];running=0.
    print('start',key,'steps',STEPS,'params',params,flush=True)
    for i,x in enumerate(batches,1):
        for g in opt.param_groups:g['lr']=lr*min(i/40.,1.)
        opt.zero_grad(set_to_none=True)
        loss=net.loss(x)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        running+=float(loss.detach())
        if i%250==0 or i==STEPS:
            history.append((i,running/(i%250 or 250)/math.log(2),time.monotonic()-start))
            running=0.
            print(key,'step',history[-1],flush=True)
    net.eval()
    seconds=time.monotonic()-start
    t.save(net.state_dict(),OUT/(key+'.pt'))
    result=dict(key=key,mode=mode,seed=seed,steps=STEPS,params=params,targets=TARGETS_PER_STEP*STEPS,
                targetsha=targetsha,training_seconds=seconds,history=history,smoke=SMOKE,
                torch=t.__version__,threads=NT,heads=HEADS,fields=FIELDS,window_delta=verify(net),eval={})
    arrays={}
    for split,(x,docs) in test.items():
        parts=[];worst=0.
        for chunk in x.split(8):
            v,error=metrics(net,chunk)
            parts.append(v);worst=max(worst,error)
        v=np.concatenate(parts)
        assert np.isfinite(v).all()
        arrays[split]=v;arrays[split+'_docs']=docs
        result['eval'][split]=dict(sha=arrayhash(x),positions=len(x)*256,margin_error=worst)
        print('score',key,split,'accuracy',np.round(v[:,:,0].mean(0),4).tolist(),flush=True)
    np.savez_compressed(OUT/(key+'.npz'),**arrays)
    rec.write_text(json.dumps(result,indent=2))

def write_rows(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def summarize():
    rows=[];effects=[];meta=[];data={}
    rng=np.random.default_rng(19511)
    for path in sorted(OUT.glob('loop-*-s*.json')):
        r=json.loads(path.read_text())
        meta.append(r)
        with np.load(OUT/(r['key']+'.npz')) as z:
            for split in r['eval']:
                x=z[split].astype(float)
                docs=z[split+'_docs']
                if split=='pg':x=np.stack([x[docs==j].mean(0) for j in np.unique(docs)])
                for j,name in enumerate(HEADS):
                    vals=x[:,j].copy()
                    vals[:,[0,2,3,4]]*=100
                    row={k:r[k] for k in ('mode','seed','params','steps','targets','targetsha','training_seconds','window_delta')}
                    row.update(split=split,head=name,**r['eval'][split],**dict(zip(FIELDS,vals.mean(0))))
                    rows.append(row)
                    data[r['mode'],r['seed'],split,name]=vals
    if not rows:return
    for s in set(r['seed'] for r in meta):assert len({r['targetsha'] for r in meta if r['seed']==s})==1
    for split in ('pg','wiki'):assert len({r['eval'][split]['sha'] for r in meta})==1
    write_rows(OUT/'loop_runs.csv',rows)
    pairs=[]
    for mode in MODES:
        for name in HEADS:
            if name!='r32':pairs.append((mode,name,mode,'r32'))
        for a,b in [('r8','r8_d6'),('r16','r16_d6'),('r64','r32_d7'),('r128','r32_d8')]:
            pairs.append((mode,a,mode,b))
    for mode in MODES[1:]:
        for name in ('r8','r16','r32','r64','r128'):
            pairs.append(('tied',name,mode,name))
    for a,h1,b,h2 in pairs:
        for split in ('pg','wiki'):
            seeds=[s for s in SEEDS if (a,s,split,h1) in data and (b,s,split,h2) in data]
            if not seeds:continue
            u=np.mean([data[a,s,split,h1] for s in seeds],axis=0)
            v=np.mean([data[b,s,split,h2] for s in seeds],axis=0)
            ix=rng.integers(len(u),size=(5000,len(u)))
            z=(u-v)[:,:2]
            lo,hi=np.percentile(z[ix].mean(1),[2.5,97.5],axis=0)
            effects.append(dict(left=a,name1=h1,right=b,name2=h2,split=split,seeds=' '.join(map(str,seeds)),
                                groups=len(u),acc1=u[:,0].mean(),acc2=v[:,0].mean(),bpb1=u[:,1].mean(),bpb2=v[:,1].mean(),
                                dacc=z[:,0].mean(),acc_low=lo[0],acc_high=hi[0],dbpb=z[:,1].mean(),bpb_low=lo[1],bpb_high=hi[1]))
    write_rows(OUT/'loop_contrasts.csv',effects)
    means=[]
    for mode in MODES:
        for split in ('pg','wiki'):
            for name in HEADS:
                g=[data[mode,s,split,name] for s in SEEDS if (mode,s,split,name) in data]
                if g:means.append(dict(mode=mode,split=split,head=name,seeds=len(g),**dict(zip(FIELDS,np.mean(g,axis=(0,1))))))
    write_rows(OUT/'loop_means.csv',means)
    print('summary',len(meta),'runs',len(effects),'contrasts',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':
        summarize()
    else:
        print('versions',t.__version__,np.__version__,'threads',NT,'smoke',SMOKE,flush=True)
        train,test=corpora()
        print('training bytes per model',STEPS*TARGETS_PER_STEP,flush=True)
        for s in (SEEDS[:1] if SMOKE else SEEDS):
            for mode in MODES:
                train_one(train,test,mode,s)
        summarize()
