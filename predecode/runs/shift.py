"""Language modelling on held-out English Wikipedia + out-of-domain newswire."""
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
import time,os,json,tempfile,hashlib,math,random,requests
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,torch as t,torch.nn as nn,torch.nn.functional as F
os.environ['TOKENIZERS_PARALLELISM']='false'
cache=Path('cache') if Path('cache').is_dir() else Path(tempfile.mkdtemp())
out=Path('data') if Path('data').is_dir() else Path('.')
def get(split):
    if split=='news':
        key='fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet'
    else:
        key='Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'+split+'-00000-of-00001.parquet'
    file=cache/('w2-'+split+'.parquet')
    if not file.exists():
        for i in range(5):
            try:
                r=requests.get('https://huggingface.co/datasets/'+key,timeout=100)
                r.raise_for_status();file.write_bytes(r.content);break
            except Exception:
                if i==4:raise
                time.sleep(i+1)
    return [s.strip()+'\n' for s in pq.read_table(file,columns=['text']).column(0).to_pylist() if s.strip()]
def corpus(size=4096):
    train=get('train')
    tok=Tokenizer(models.BPE())
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(train,trainer=trainers.BpeTrainer(vocab_size=size,special_tokens=['[MASK]'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    tok.save(str(out/'ring-tokenizer.json'))
    print('vocab',tok.get_vocab_size(),hashlib.sha256((out/'ring-tokenizer.json').read_bytes()).hexdigest(),flush=True)
    data={}
    for split in ['train','validation','test','news']:
        rows=train if split=='train' else get(split)
        v=np.array([i for enc in tok.encode_batch(rows) for i in enc.ids],dtype=np.int64)
        print(split,len(v),hashlib.sha256(v.tobytes()).hexdigest(),flush=True)
        assert v.min()>0 and v.max()<size
        data[split]=t.from_numpy(v)
    return data
"""One stream. At layer l, position i has read the interval [i-sum b, i] mod N."""
import math,numpy as np,torch as t,torch.nn as nn,torch.nn.functional as F
def schedule(N,L):
    return [((i+1)*(N-2))//L-(i*(N-2))//L for i in range(L)]
class Block(nn.Module):
    def __init__(self,width,H,N,k,setting):
        super().__init__()
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.proj=nn.Linear(width,width,bias=False)
        self.ff=nn.Sequential(nn.Linear(width,width*4),nn.GELU(),nn.Linear(width*4,width))
        self.attln=nn.LayerNorm(width);self.ffln=nn.LayerNorm(width)
        self.H=H;self.width=width;self.k=k;self.setting=setting
        i=t.arange(N);d=i[:,None]-i
        self.register_buffer('offset',d+N-1,persistent=False)
        if setting in ('ring','plain','leak','far'):
            allowed=d.remainder(N)<=k
        elif setting in ('causal','bi'):allowed=d>=0
        elif setting=='mlm':allowed=t.ones_like(d,dtype=t.bool)
        else:raise ValueError(setting)
        self.register_buffer('allowed',allowed,persistent=False)
        # Shared form and parameter count. Learned signed relative-position bias per head.
        self.bias=nn.Parameter(t.zeros(H,2*N-1))
    def forward(self,x):
        B,N,D=x.shape
        z=self.attln(x)
        q,k,v=self.qkv(z).view(B,N,3,self.H,D//self.H).permute(2,0,3,1,4).unbind(0)
        bias=self.bias[:,self.offset].masked_fill(~self.allowed,-t.inf)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=bias[None].to(q.dtype))
        if self.setting in ('ring','far','leak'):
            # Both paths read pre-layer states. Never roll the attention output itself.
            left,right=x.chunk(2,-1)
            x=t.cat((left,right.roll(self.k,1)),-1)
        x=x+self.proj(y.transpose(1,2).reshape(B,N,D))
        return x+self.ff(self.ffln(x))
class RingLM(nn.Module):
    def __init__(self,mode,N=66,V=4096,D=96,H=4,L=4):
        super().__init__()
        assert L%2==0 and D%H==0 and D%2==0 and N>=L+2
        self.mode=mode;self.N=N;self.V=V;self.D=D
        self.embedding=nn.Embedding(V,D)
        b=schedule(N,L)
        if mode=='leak':b[-1]+=1
        self.layers=nn.ModuleList(Block(D,H,N,b[i],mode) for i in range(L))
        self.norm=nn.LayerNorm(D)
        self.apply(self.init)
        with t.no_grad():
            for mod in self.layers:
                mod.proj.weight.div_(math.sqrt(2*L));mod.ff[-1].weight.div_(math.sqrt(2*L))
    def init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if getattr(m,'bias',None) is not None:nn.init.zeros_(m.bias)
    def encode(self,x):
        n=x.shape[1];m=self.mode
        if m=='bi':
            a,b=x,x.flip(1)
            for i,block in enumerate(self.layers):
                if i%2==0:a=block(a)
                else:b=block(b)
            left=F.pad(a[:,:-1],(0,0,1,0))
            right=F.pad(b[:,:-1],(0,0,1,0)).flip(1)
            z=(left+right)*(.5**.5)
        else:
            for block in self.layers:x=block(x)
            if m in ('ring','plain','leak','far'):z=x.roll(1,1)
            elif m=='causal':z=F.pad(x[:,:-1],(0,0,1,0))
            else:z=x
        return self.norm(z)
    def forward(self,ids,ix=None):
        h=self.encode(self.embedding(ids))
        if ix is not None:h=h.reshape(-1,self.D)[ix]
        return F.linear(h,self.embedding.weight)
@t.no_grad()
def invariance(net,device):
    n=net.N
    x=t.randint(1,net.V,(1,n),device=device).expand(n,-1).clone()
    i=t.arange(n,device=device)
    y=x.clone();y[i,i]=1+(y[i,i]%(net.V-1))
    a=net(x,i*(n+1));b=net(y,i*(n+1))
    return (a-b).abs().amax(-1).cpu().numpy()
def topology(net):
    # Boolean graph reachability, independent of weights.
    n=net.N
    A=np.eye(n,dtype=bool)
    for layer in net.layers:
        A=layer.allowed.cpu().numpy()@A
    return np.roll(A,1,axis=0)
"""Dense all-but-self prediction through fixed permutations and position-wise learned blocks."""
class ShiftBlock(nn.Module):
    def __init__(self,width,hidden,offsets):
        super().__init__()
        self.offsets=offsets
        self.ln=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,width))
        assert width%len(offsets)==0
    def forward(self,x):
        z=t.cat([q.roll(s,1) if s else q for q,s in zip(x.chunk(len(self.offsets),dim=-1),self.offsets)],dim=-1)
        return z+self.ff(self.ln(z))
def verify_support(n,plan):
    support={0}
    hist=[]
    for S in plan:
        support={(a+b)%n for a in support for b in S}
        hist.append(len(support))
    assert support==set(range(n-1)),(support,plan)
    return hist
def plan_for(n,m):
    if n==66:
        schedules={'binary':[1,2,4,8,16,32,1],
                   'reverse':[1,32,16,8,4,2,1],
                   'paired':[1,1,2,4,8,16,32],
                   'zigzag':[1,32,2,16,4,8,1]}
        if m in schedules:return [(0,v) for v in schedules[m]]
        if m=='four':return [(0,1,2,3),(0,4,8,12),(0,16,32,48),(0,1)]
        if m=='eight':return [tuple(range(8)),tuple(range(0,64,8)),(0,1)]
    if n==65 and m=='binary':return [(0,2**i) for i in range(6)]
    if n==257 and m=='binary':return [(0,2**i) for i in range(8)]
    raise ValueError((n,m))
class ShiftLM(nn.Module):
    def __init__(self,mode,N=66,V=4096,D=96,H=4,L=4):
        super().__init__()
        self.mode=mode;self.N=N;self.V=V;self.D=D
        plan=plan_for(N,mode)
        hist=verify_support(N,plan)
        hidden=round((L*6*D/len(plan))/16)*16
        print('plan',mode,plan,hist,'hidden',hidden,flush=True)
        self.embedding=nn.Embedding(V,D)
        self.layers=nn.ModuleList(ShiftBlock(D,hidden,S) for S in plan)
        self.norm=nn.LayerNorm(D)
        self.apply(lambda m: RingLM.init(self,m))
        with t.no_grad():
            for mod in self.layers:mod.ff[-1].weight.div_(math.sqrt(2*len(plan)))
    def encode(self,x):
        for block in self.layers:x=block(x)
        return self.norm(x.roll(1,1))
    def forward(self,ids,ix=None):
        h=self.encode(self.embedding(ids))
        if ix is not None:h=h.reshape(-1,self.D)[ix]
        return F.linear(h,self.embedding.weight)
def build_net(kind,**kwargs):
    cls=RingLM if kind in ('mlm','plain','ring','bi','causal') else ShiftLM
    return cls(kind,**kwargs)
"""Matched steps, same examples, sparse MLM output and common evaluation positions."""
from contextlib import nullcontext
import time,os,json,math,random
import numpy as np,torch as t,torch.nn.functional as F
def chunks(seq,n,N,seed):
    # Non-overlapping windows sampled without replacement.
    g=t.Generator().manual_seed(seed)
    q=seq[:(len(seq)//N)*N].view(-1,N)
    return q[t.randperm(len(q),generator=g)[:n]]
def mask_items(x,p,g):
    N=x.numel();k=round(p*N)
    ix=t.randperm(N,device=x.device,generator=g)[:k]
    z=x.clone().view(-1)
    z[ix]=0
    return z.reshape(x.shape),ix
def context(dev):
    return t.autocast('cuda',dtype=t.float16) if dev.startswith('cuda') else nullcontext()
def sync_device(dev):
    if dev.startswith('cuda'):t.cuda.synchronize()
@t.inference_mode()
def score_model(net,v,dev,mb=48):
    net.eval();n,N=v.shape
    exact=net.mode=='mlm'
    loss=[];acc=[];rank5=[]
    for i in range(0,n*(N if exact else 1),mb):
        if exact:
            u=t.arange(i,min(i+mb,n*N))
            target=v[u//N,u%N].to(dev)
            ids=v[u//N].clone()
            ids[t.arange(len(u)),u%N]=0
            ids=ids.to(dev);index=(t.arange(len(u))*N+u%N).to(dev)
        else:
            ids=v[i:i+mb].to(dev);target=ids.reshape(-1);index=None
        with context(dev):
            a=net(ids,index).view(-1,net.V)
        a=a.float()
        loss.append(F.cross_entropy(a,target,reduction='none').cpu())
        top=a.topk(5,-1).indices
        acc.append((top[:,0]==target).cpu())
        rank5.append((top==target[:,None]).any(-1).cpu())
    net.train()
    return dict(nll=t.cat(loss).reshape(n,N).numpy(),correct=t.cat(acc).reshape(n,N).numpy(),hit5=t.cat(rank5).reshape(n,N).numpy())
def train(mode,data,dev,cfg,seed=139):
    N=cfg['N'];B=cfg['B'];steps=cfg['steps'];rate=cfg['rate'];V=cfg['V']
    t.manual_seed(seed)
    kind='mlm' if mode.startswith('mlm') else mode
    net=build_net(kind,**{k:cfg[k] for k in ('N','D','H','V','L')}).to(dev)
    count=sum(p.numel() for p in net.parameters())
    label=f"{mode}-{seed}"
    opt=t.optim.AdamW(net.parameters(),lr=rate,betas=(.9,.98),weight_decay=.03)
    scaler=t.amp.GradScaler('cuda',enabled=dev.startswith('cuda'),init_scale=512)
    gen=t.Generator(device=dev).manual_seed(seed*41+495)
    trainset=data['train'].to(dev)
    first=t.randint(len(trainset)-N,(steps,B),generator=gen,device=dev)
    pos=t.arange(N,device=dev)[None]
    history=[];losses=[];skips=0
    sync_device(dev);tic=time.monotonic()
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr']=rate*min(1,(i+1)/max(10,.06*steps))*(.15+.85*math.cos(math.pi*i/(2*steps))**2)
        x=trainset[first[i,:,None]+pos]
        if kind=='mlm':
            corrupted,ix=mask_items(x,float(mode[3:])/100.,gen)
            y=x.reshape(-1)[ix]
        elif kind=='causal':
            corrupted=x;ix=None;y=x.reshape(-1).clone();y[::N]=-100
        else:corrupted=x;ix=None;y=x.reshape(-1)
        with context(dev):
            pred=net(corrupted,ix).reshape(-1,V)
            loss=F.cross_entropy(pred,y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        t.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        old=scaler.get_scale()
        scaler.step(opt);scaler.update()
        if scaler.get_scale()<old:skips+=1
        losses.append(float(loss.detach()))
        if (i+1)%max(10,steps//10)==0 or i in [0,19,steps-1]:
            sync_device(dev)
            row=dict(step=i+1,loss=float(np.mean(losses)),seconds=time.monotonic()-tic)
            print(label,row,flush=True)
            assert np.isfinite(row['loss'])
            history.append(row);losses=[]
    sync_device(dev);wall=time.monotonic()-tic
    rec=dict(mode=mode,seed=seed,params=count,training=history,train_seconds=wall,skipped=skips,config=cfg,
             device=t.cuda.get_device_name() if dev.startswith('cuda') else 'cpu',torch=t.__version__,eval={})
    if kind!='mlm':
        delta=invariance(net,dev)
        rec['delta']=float(delta.max())
        assert rec['delta']==0.
    t.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/(label+'.pt'))
    for split,seed0 in [('test',231),('news',281)]:
        v=chunks(data[split],cfg['eval'],N,seed0)
        sync_device(dev);start=time.monotonic()
        stats=score_model(net,v,dev,mb=cfg['evalbatch'])
        sync_device(dev);seconds=time.monotonic()-start
        record={k:float(np.mean(z[:,1:-1])) for k,z in stats.items()}
        record['seconds']=seconds
        rec['eval'][split]=record
        np.savez_compressed(out/(label+'-'+split+'.npz'),**stats)
        print(split,label,record,flush=True)
    (out/(label+'.json')).write_text(json.dumps(rec,indent=2))
    print('done',label,flush=True)
if __name__=='__main__':
    t.set_num_threads(3)
    print(t.__version__,flush=True)
    cfg=dict(N=66,D=96,H=4,L=4,B=32,V=4096,steps=1200,eval=96,evalbatch=48,rate=.0025)
    jobs=['binary','four','reverse','paired','eight']
    if os.getenv('SMOKE'):
        t.set_num_threads(1)
        cfg.update(B=3,steps=2,eval=2,D=32,evalbatch=6)
        data={s:t.randint(1,cfg['V'],(5000,)) for s in ['train','test','news']}
        out=Path('cache')
    else:data=corpus(cfg['V'])
    for job in jobs:train(job,data,'cpu',cfg)
