"""One-file CPU experiment. Classification with binary merging and unlabelled layout estimation."""
import os
from pathlib import Path
ON_KAGGLE=Path('/kaggle/working').is_dir()
NT=int(os.getenv('CLASSIFY_THREADS','3' if ON_KAGGLE else '1'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]=str(NT)
import io,sys,time,json,csv,hashlib,math,zipfile,tempfile,wave,collections
import numpy as np, requests, pyarrow.parquet as pq, torch as t
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
t.set_num_threads(NT)
t.set_num_interop_threads(1)
SMOKE=os.getenv('SMOKE','')
TASKS=os.getenv('CLASSIFY_TASKS','speech,fashion,cifar,svhn').split(',')
SEEDS=list(map(int,os.getenv('CLASSIFY_SEEDS','173,821').split(',')))
if SMOKE:SEEDS=SEEDS[:1]
OUT=Path(os.getenv('CLASSIFY_OUT','.' if ON_KAGGLE else ('cache/classify-smoke' if SMOKE else 'results/classify')))
OUT.mkdir(exist_ok=True,parents=True)
CACHE=Path(tempfile.mkdtemp()) if ON_KAGGLE else Path('cache/classify')
CACHE.mkdir(exist_ok=True,parents=True)
BATCH=192
SUPPORT=(1,4,16,64,128)
DRAWS=2 if SMOKE else 16
CORPORA={
 'fashion':('zalando-datasets/fashion_mnist','531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2','fashion_mnist',
            'a5769a70af055b15ada8bd3dad9057557554fdd30e17cba45e7ef0f8bf79c5bb',
            'fb36d8b5b74a491bce99357dcee62a32d347a356ea2a35d1c9057e7a7435ca5a'),
 'cifar':('uoft-cs/cifar10','0b2714987fa478483af9968de7c934580d0bb9a2','plain_text',
          '8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883',
          '841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'),
 'svhn':('ufldl-stanford/svhn','f9e1717d73324ebbc1ece84267ccd80d0aca0690','cropped_digits',
         '3f65cd79069d9d25048d58171cd729db01dd4aa7e7f597ce7fdd65efffe81013',
         'd192ecc88ace148c87b907b11c7372647d09f3552ecf937021d8336be2efdbde')}
SPEECH_URL='https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip'
SPEECH_SHA='49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()
def get(name,url,digest):
    p=CACHE/name
    if not ON_KAGGLE:
        for loc in ('../cache/geometry/','../../frontier/cache/'):
            q=Path(loc+name)
            if q.exists() and sha(q)==digest:return q
    if p.exists() and sha(p)==digest:return p
    for attempt in range(5):
        try:
            with requests.get(url,timeout=140,stream=True) as r:
                r.raise_for_status()
                with p.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
            if sha(p)!=digest:raise ValueError('digest mismatch '+name)
            return p
        except Exception:
            if attempt==4:raise
            time.sleep(2**attempt)
def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()

def image_file(task,split):
    stem=task+'-'+split
    local=Path('../cache/geometry')/(stem+'.npz')
    if not ON_KAGGLE and local.exists():
        with np.load(local) as z:return z['x'],z['y']
    ds,rev,folder,trsha,tesha=CORPORA[task]
    uri='https://huggingface.co/datasets/'+ds+'/resolve/'+rev+'/'+folder+'/'+split+'-00000-of-00001.parquet'
    f=pq.ParquetFile(get(stem+'.parquet',uri,trsha if split=='train' else tesha))
    images=[];labels=[]
    for batch in f.iter_batches(batch_size=1024,use_threads=False):
        z=batch.to_pydict()
        which='img' if 'img' in z else 'image'
        images.append(np.stack([np.asarray(Image.open(io.BytesIO(v['bytes']))) for v in z[which]]))
        labels.extend(z['label'])
    return np.concatenate(images),np.asarray(labels,dtype=np.int64)
def patches(images):
    x=t.from_numpy(images)
    if x.ndim==3:x=F.pad(x,(2,2,2,2)).unsqueeze(-1)
    assert x.shape[1:3]==(32,32) and x.dtype==t.uint8
    return x.reshape(len(x),16,2,16,2,-1).permute(0,1,3,2,4,5).reshape(len(x),256,-1)
def image_data(task):
    pool,y=image_file(task,'train')
    xte,yte=image_file(task,'test')
    perm=np.random.default_rng(6145).permutation(len(pool))
    ncal=128 if SMOKE else 2048
    ic=perm[:ncal];it=perm[ncal:ncal+512] if SMOKE else perm[ncal:]
    if SMOKE:
        ix=np.random.default_rng(36).permutation(len(xte))[:128]
        xte=xte[ix];yte=yte[ix]
    xtr=patches(pool[it]);xcal=patches(pool[ic])
    return xtr,t.from_numpy(y[it]).long(),xcal,patches(xte),t.from_numpy(yte).long(),np.arange(len(yte))
def logmels(frames):
    x=t.from_numpy(np.stack(frames)).float()/32768.
    fy=t.linspace(0,8000,257)
    lo,hi=[2595*math.log10(1+a/700) for a in (30,7600)]
    points=700*(10**(t.linspace(lo,hi,42)/2595.)-1.)
    left=(fy[:,None]-points[:-2])/(points[1:-1]-points[:-2])
    right=(points[2:]-fy[:,None])/(points[2:]-points[1:-1])
    filters=t.minimum(left,right).clamp(min=0)
    fft=t.stft(x,n_fft=512,hop_length=250,win_length=480,window=t.hann_window(480),
               center=True,pad_mode='constant',return_complex=True)
    return (1000*fft[:,:,:64].transpose(1,2).abs().square().matmul(filters)).log1p()
def speech_data():
    source=get('speech.zip',SPEECH_URL,SPEECH_SHA)
    with zipfile.ZipFile(source) as f:
        names=sorted(z for z in f.namelist() if z.startswith('mini_speech_commands/') and z.endswith('.wav'))
        classes=sorted({z.split('/')[1] for z in names})
        assert len(classes)==8 and len(names)==8000
        speaker=[z.split('/')[-1].split('_nohash_')[0] for z in names]
        groupcodes=np.unique(speaker,return_inverse=True)[1]
        split=np.array([int(hashlib.sha256(v.encode()).hexdigest()[:8],16)%100 for v in speaker])
        train,cal,test=map(np.flatnonzero,(split<70,(split>=70)&(split<80),split>=80))
        assert not set(groupcodes[train])&set(groupcodes[test])
        assert not set(groupcodes[cal])&(set(groupcodes[train])|set(groupcodes[test]))
        if SMOKE:
            rng=np.random.default_rng(991);train=rng.permutation(train)[:512]
            cal=rng.permutation(cal)[:128];test=rng.permutation(test)[:128]
        def transform(ix):
            chunks=[];labels=[];buf=[]
            for j in ix:
                name=names[j];labels.append(classes.index(name.split('/')[1]))
                with wave.open(io.BytesIO(f.read(name)),'rb') as wav:
                    assert wav.getframerate()==16000 and wav.getsampwidth()==2 and wav.getnchannels()==1
                    raw=np.frombuffer(wav.readframes(16000),dtype='<i2')
                buf.append(np.pad(raw,(0,16000-len(raw))))
                if len(buf)>=128:chunks.append(logmels(buf));buf=[]
            if buf:chunks.append(logmels(buf))
            return t.cat(chunks),t.tensor(labels,dtype=t.long)
        xtr,ytr=transform(train);xcal,_=transform(cal);xte,yte=transform(test)
    mu=xtr.mean((0,1));sd=xtr.std((0,1)).clamp_min(.01)
    def norm(x):return ((x-mu)/sd).clamp(-6,6)
    return norm(xtr),ytr,norm(xcal),norm(xte),yte,groupcodes[test]

def features(x):
    return x.float()/127.5-1. if x.dtype==t.uint8 else x

def layout(order):
    """Bit k of a contiguous leaf index is the input-coordinate bit order[k]."""
    assert sorted(order)==list(range(len(order)))
    out=t.zeros(1<<len(order),dtype=t.long)
    position=t.arange(len(out))
    for k,j in enumerate(order):out+=((position>>k)&1)<<int(j)
    assert t.unique(out).numel()==len(out)
    return out

def signatures(x):
    """Per-sample mean squared differences for each XOR bit and each channel."""
    logits=[]
    bits=x.shape[1].bit_length()-1
    assert x.shape[1]==1<<bits
    for xb in x.split(160):
        values=features(xb)
        planes=[]
        for j in range(bits):
            z=values.reshape(len(xb),-1,2,1<<j,x.shape[-1])
            planes.append((z[:,:,0]-z[:,:,1]).square().mean((1,2)))
        logits.append(t.stack(planes,1))
    return t.cat(logits).numpy().astype(float)

def rank(sig):
    return tuple(map(int,np.argsort(sig.mean(1),kind='stable')))

def infer(sig_ref,sig_y):
    # Candidate algorithms see only the source and observed destination statistics.
    ordered=rank(sig_y)
    delta=np.log(sig_ref+1e-6)[:,None]-np.log(sig_y+1e-6)[None]
    rr,cc=linear_sum_assignment((delta**2).mean(-1))
    assert np.array_equal(rr,np.arange(len(rr)))
    profile=tuple(int(cc[j]) for j in rank(sig_ref))
    return ordered,profile

def choose(xtr,xcal):
    n=xtr.shape[1];L=n.bit_length()-1
    asc=tuple(range(L));desc=asc[::-1]
    morton=tuple(v for j in range(L//2) for v in (j,j+L//2))
    random=tuple(map(int,np.random.default_rng(6754).permutation(L)))
    hidden=tuple(map(int,np.random.default_rng(21447).permutation(L)))
    def effective(order):return tuple(hidden[j] for j in order)
    def transformed(x):return x.index_select(1,layout(hidden))
    ix=np.random.default_rng(1147).permutation(len(xtr))[:min(4096,len(xtr))]
    anchor=xtr[ix]
    s=signatures(anchor).mean(0)
    order=rank(s)
    target=signatures(transformed(anchor)).mean(0)
    assert np.allclose(target,s[list(hidden)],rtol=3e-5,atol=2e-6)
    assert effective(rank(target))==order,(hidden,rank(target),order)
    assert t.equal(transformed(anchor[:8])[:,layout(rank(target))],anchor[:8,layout(order)])
    controls=dict(mse=order,asc=asc,desc=desc,random=random)
    if L==8:controls['morton']=morton
    for key in list(controls):
        if key=='random':continue
        obs=rank(target) if key=='mse' else controls[key]
        controls['hidden_'+key]=effective(obs)
    # Disjoint calibration. No source counterparts, no labels.
    cal=signatures(transformed(xcal))
    rng=np.random.default_rng(2859)
    recovery={}
    for count in SUPPORT:
        for name in ('mse','profile'):recovery[f'{name}_{count}']=[]
        for _ in range(DRAWS):
            idx=rng.choice(len(cal),count,replace=False)
            orders=infer(s,cal[idx].mean(0))
            for name,obs in zip(('mse','profile'),orders):
                recovery[f'{name}_{count}'].append(effective(obs))
    # A network trained on clean ordered leaves receives scrambled inputs without correction.
    recovery['uncorrected']=[effective(order)]*DRAWS
    recovery['oracle']=[order]*DRAWS
    meta=dict(cues=s.mean(1).tolist(),order=order,hidden=hidden,measured_hidden_order=rank(target),
              controls=controls,recovery=recovery,anchor_size=len(ix),anchor_index_sha=hashlib.sha256(ix.tobytes()).hexdigest())
    return controls,recovery,meta

class Collapse(nn.Module):
    def __init__(self,L,P,D,K):
        super().__init__()
        self.stages=nn.ModuleList(nn.Sequential(nn.Linear(2*(P if i==0 else D),D),nn.LayerNorm(D),nn.GELU())
                                  for i in range(L))
        self.head=nn.Linear(D,K)
    def forward(self,x):
        for block in self.stages:
            x=block(x.reshape(len(x),x.shape[1]//2,2*x.shape[2]))
        return self.head(x[:,0])

class CNN(nn.Module):
    def __init__(self,P,K,voice):
        super().__init__()
        self.voice=voice
        layers=[];channels=1 if voice else P
        widths=(24,48,80,96)
        for width in widths:
            layers.extend([nn.Conv2d(channels,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),
                           nn.MaxPool2d(2)])
            channels=width
        self.layers=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(channels*(8 if voice else 1),K))
    def forward(self,x):
        if self.voice:z=x[:,None]
        else:z=x.reshape(len(x),16,16,-1).permute(0,3,1,2)
        return self.head(self.layers(z))

@t.inference_mode()
def evaluate(net,x,order):
    net.eval()
    route=layout(order) if order is not None else None
    outputs=[]
    for xb in x.split(256):
        z=features(xb.index_select(1,route) if route is not None else xb)
        outputs.append(net(z).argmax(-1).cpu())
    return t.cat(outputs).numpy().astype('int16')

def train(task,xtr,ytr,xte,mode,seed,features_order):
    voice=task=='speech';P=xtr.shape[-1];L=xtr.shape[1].bit_length()-1
    D=64 if voice else 32
    nclass=8 if voice else 10
    epochs=(26 if voice else 10) if not SMOKE else 1
    t.manual_seed(seed)
    net=CNN(P,nclass,voice) if mode=='cnn' else Collapse(L,P,D,nclass)
    nparams=sum(p.numel() for p in net.parameters())
    gen=t.Generator().manual_seed(seed+974)
    train_x=xtr if features_order is None else xtr.index_select(1,layout(features_order))
    steps=epochs*math.ceil(len(ytr)/BATCH)
    it=0;history=[];start=time.monotonic()
    optimizer=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,foreach=True)
    state=hashlib.sha256()
    for epoch in range(epochs):
        net.train()
        order=t.randperm(len(ytr),generator=gen);state.update(order.numpy().tobytes())
        total=0.
        for ix in order.split(BATCH):
            it+=1
            lr=.003*min(1,it/max(1,.05*steps))*(.1+.9*math.cos(math.pi*it/(2*steps))**2)
            for g in optimizer.param_groups:g['lr']=lr
            xb=features(train_x[ix])
            optimizer.zero_grad(set_to_none=True)
            out=net(xb)
            loss=F.cross_entropy(out,ytr[ix],label_smoothing=.03)
            loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach())*len(ix)
        history.append([epoch+1,total/len(ytr),time.monotonic()-start])
        if epoch==0 or epoch==epochs-1 or (epoch+1)%5==0:print(task,mode,seed,'epoch',history[-1],flush=True)
    assert it==steps and np.isfinite(total)
    rec=dict(params=nparams,D=D if mode!='cnn' else None,L=L,epochs=epochs,steps=steps,train_n=len(ytr),examples_sha=state.hexdigest(),
             train_seconds=time.monotonic()-start,history=history,effective_order=features_order)
    return net,rec

@t.inference_mode()
def explicit(net,x,order):
    """Match the fast leaf gather with consecutive pairs of original coordinates."""
    net.eval()
    y=features(x[:3])
    positions=t.arange(x.shape[1])
    for j,block in zip(order,net.stages):
        which=(positions>>j)&1
        left=positions[which==0]
        right=positions[which==1]
        assert t.equal(left^(1<<j),right)
        y=block(t.cat((y[:,which==0],y[:,which==1]),dim=-1))
        positions=left
    full=net(features(x[:3].index_select(1,layout(order))))
    actual=net.head(y[:,0])
    err=float((actual-full).abs().max())
    assert err<1e-4,err
    return err

def one(task,seed,xtr,ytr,xcal,xte,yte,groups,controls,recovery,shared):
    name=f'tree-{task}-{seed}'
    path=OUT/(name+'.json')
    if path.exists() and (OUT/(name+'.npz')).exists():
        old=json.loads(path.read_text())
        if old['smoke']==SMOKE:return
    stats=dict(task=task,seed=seed,smoke=SMOKE,ntrain=len(xtr),ncal=len(xcal),ntest=len(xte),
               draw_count=DRAWS,torch=t.__version__,threads=NT,shared=shared,experiments={},aliases={})
    arrays=dict(labels=yte.numpy().astype('int16'),groups=np.asarray(groups))
    lookup={};weights={}
    planned=list(controls.items())
    if task in ('cifar','speech'):planned.append(('cnn',None))
    for mode,order in planned:
        if order in lookup:
            alias=lookup[order]
            arrays['pred_'+mode]=arrays['pred_'+alias]
            stats['aliases'][mode]=alias
            continue
        lookup[order]=mode
        print('begin',name,mode,order,flush=True)
        net,rec=train(task,xtr,ytr,xte,mode,seed,order)
        pred=evaluate(net,xte,order)
        arrays['pred_'+mode]=pred
        rec['accuracy']=float(np.mean(pred==arrays['labels']))
        if order is not None:rec['max_direct_difference']=explicit(net,xte,order)
        weights[mode]=net.state_dict()
        stats['experiments'][mode]=rec
        print('score',name,mode,round(rec['accuracy'],6),flush=True)
        if mode=='mse':
            cache={order:pred}
            for setting,routes in recovery.items():
                vectors=[]
                for route in routes:
                    if route not in cache:cache[route]=evaluate(net,xte,route)
                    vectors.append(cache[route])
                arrays['cal_'+setting]=np.stack(vectors)
            stats['unique_inference_orders']=len(cache)
            assert np.array_equal(arrays['cal_oracle'][0],pred)
            print('distinct calibration orders',name,len(cache),flush=True)
    assert np.array_equal(arrays['pred_hidden_mse'],arrays['pred_mse'])
    assert len({r['examples_sha'] for r in stats['experiments'].values()})==1
    t.save(weights,OUT/(name+'.pt'))
    np.savez_compressed(OUT/(name+'.npz'),**arrays)
    path.write_text(json.dumps(stats,indent=2))

def save(rows,name):
    if not rows:return
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def summarize():
    rows=[];transfer=[]
    for p in sorted(OUT.glob('tree-*-*.json')):
        r=json.loads(p.read_text())
        if not p.with_suffix('.npz').exists():continue
        with np.load(p.with_suffix('.npz')) as z:
            common={k:r[k] for k in ('task','seed','ntrain','ncal','ntest')}
            labels=z['labels']
            for name in z.files:
                if name.startswith('pred_'):
                    method=name[5:];actual=r['aliases'].get(method,method)
                    info=r['experiments'][actual]
                    sub={k:info[k] for k in ('params','epochs','steps','examples_sha','train_seconds','effective_order')}
                    acc=(z[name]==labels).mean()
                    assert abs(acc-info['accuracy'])<1e-7
                    rows.append(dict(**common,mode=method,trained_as=actual,accuracy=100*acc,**sub))
                if name.startswith('cal_'):
                    setting=name[4:]
                    selected=r['shared']['recovery'][setting]
                    ok=np.mean([v==r['shared']['order'] for v in selected])
                    by=(z[name]==labels[None]).mean(1)
                    transfer.append(dict(**common,setting=setting,n_draws=len(by),order_recovered=100*ok,
                                         accuracy=100*by.mean(),draw_sd=100*by.std()))
    save(rows,'classify_runs.csv');save(transfer,'classify_transfer.csv')
    print('summary',len(rows),'classifications and',len(transfer),'calibration results',flush=True)

def task_run(task):
    print('start',task,'threads',NT,'smoke',SMOKE,flush=True)
    xtr,ytr,xcal,xte,yte,groups=speech_data() if task=='speech' else image_data(task)
    nc=8 if task=='speech' else 10
    assert min(ytr.min(),yte.min())>=0 and max(ytr.max(),yte.max())<nc
    assert len(xtr)==len(ytr) and len(xte)==len(yte)==len(groups)
    controls,recovery,meta=choose(xtr,xcal)
    meta.update(train_target_sha=digest(ytr),test_target_sha=digest(yte),
                train_sample_sha=digest(xtr[:128]),test_sample_sha=digest(xte[:128]))
    print('data',task,xtr.shape,xcal.shape,xte.shape,'orders',controls,flush=True)
    for seed in SEEDS:
        one(task,seed,xtr,ytr,xcal,xte,yte,groups,controls,recovery,meta)
        summarize()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='summary':summarize()
    else:
        for task in TASKS:task_run(task)
