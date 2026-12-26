"""Crossed schedule × coordinate experiment, with channel-exchange equivariance check."""
from train import *
from route import Route
import hashlib,copy,csv
N=65
SCHEDULE={'A':[1,2,4,8,16,32],'B':[8,16,32,1,2,4]}
OUT=Path('results/ring/cross');OUT.mkdir(parents=True,exist_ok=True)
CK=Path('cache/ring/cross');CK.mkdir(parents=True,exist_ok=True)
class Cross(nn.Module):
 def __init__(self,mode,D=64):
  super().__init__()
  self.mode=mode;self.D=D
  self.tok=nn.Embedding(257,D);self.pos=nn.Parameter(t.randn(N,D)*.04)
  self.layers=nn.ModuleList(Route(D,[0,b],1) for b in SCHEDULE[mode])
  self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256)
 def forward(self,x):
  h=self.tok(x)+self.pos
  for layer in self.layers:h=layer(h)
  return self.head(self.norm(h.roll(1,dims=1)))
def coords(d):return (t.arange(N)*d)%N
def diag(m):
 idx=t.arange(N)
 x=t.arange(N).expand(N,-1).clone()
 y=x.clone();y[idx,idx]+=69
 z=m(x);z1=m(y)
 own=float((z[idx,idx]-z1[idx,idx]).abs().max())
 assert own==0
 return own
@t.no_grad()
def transport(m,x):
 other='B' if m.mode=='A' else 'A'
 u=copy.deepcopy(m)
 ix=coords(8)
 u.pos.copy_(m.pos[ix])
 plain=m(x)[:,ix]
 c=0
 for a,b,layer in zip(SCHEDULE[m.mode],SCHEDULE[other],u.layers):
  if 8*b%N==a:layer.offsets=[0,b]
  else:
   assert -8*b%N==a
   layer.offsets=[b,0];c+=a
 assert c==7
 y=x[:,ix]
 z=u(y)
 same=float((plain-z).abs().max())
 bad=copy.deepcopy(u)
 for l,b in zip(bad.layers,SCHEDULE[other]):l.offsets=[0,b]
 naive=bad(y)
 wrong=float((plain-naive).abs().mean())
 assert same<3e-5 and wrong>1e-4,(same,wrong)
 return [same,wrong]
def unit(mode,d,seed,steps):
 tag=f'{mode}{d}_{seed}_{steps}'
 if (OUT/(tag+'.json')).exists():return
 start=time.perf_counter();cpu=time.process_time()
 tr,_=data(N,'train');test,doc=data(N,'test')
 gen=t.Generator().manual_seed(seed+137)
 t.manual_seed(seed)
 m=Cross(mode);ix=coords(d);undo=ix.argsort()
 with t.no_grad():m.pos.copy_(m.pos[ix])
 opt=t.optim.AdamW(m.parameters(),lr=.004,weight_decay=.03,foreach=True)
 checksum=hashlib.sha256()
 m.train()
 for i in range(1,steps+1):
  index=t.randint(len(tr),(12,),generator=gen)
  checksum.update(index.numpy().tobytes())
  x=tr[index].long()[:,ix]
  for g in opt.param_groups:g['lr']=.004*min(i/40.,1.)
  opt.zero_grad(set_to_none=True)
  loss=F.cross_entropy(m(x).flatten(0,1),x.flatten())
  loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step()
  if i%250==0:print(tag,'step',i,round(time.perf_counter()-start,1),flush=True)
  if i!=500 and i!=steps:continue
  label=f'{mode}{d}_{seed}_{i}'
  m.eval()
  with t.no_grad():
   state=m.state_dict()
   t.save(dict(method=mode,d=d,seed=seed,step=i,state=state),CK/(label+'.pt'))
   own=diag(m)
   check=transport(m,test[:8].long())
   rows=[]
   for xb in test.split(32):
    xb=xb.long()
    p=m(xb[:,ix])[:,undo]
    hit=(p.argmax(-1)==xb).float()
    nll=F.cross_entropy(p.flatten(0,1),xb.flatten(),reduction='none').view_as(xb)
    rows.append(t.stack([nll/math.log(2),hit],dim=2).mean(1))
   met=t.cat(rows).numpy()
   np.savez_compressed(OUT/(label+'.npz'),metrics=met,docs=doc)
   row=dict(name=mode,d=d,seed=seed,steps=i,params=sum(p.numel() for p in m.parameters()),
    accuracy=float(met[:,1].mean()),bpb=float(met[:,0].mean()),own=own,
    equivariance=check[0],naive_difference=check[1],positions=int(test.numel()),
    train_order_sha256=checksum.hexdigest(),seconds=time.perf_counter()-start,cpu=time.process_time()-cpu)
   json.dump(row,open(OUT/(label+'.json'),'w'),indent=2)
   print(label,round(row['bpb'],5),round(row['accuracy'],5),check,flush=True)
  m.train()
def aggregate():
 records=[json.loads(f.read_text()) for f in sorted(OUT.glob('*.json'))]
 if not records:return
 with open(OUT/'runs.csv','w') as stream:
  w=csv.DictWriter(stream,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
 rows=[]
 for step in (500,1000):
  buckets=defaultdict(dict)
  for r in records:
   if r['steps']!=step:continue
   name=f"{r['name']}{r['d']}"
   z=np.load(OUT/f"{name}_{r['seed']}_{step}.npz")
   a=z['metrics'];docs=z['docs']
   buckets[r['seed']][name]=np.stack([a[docs==j].mean(0) for j in np.unique(docs)])
  sets=[b for b in buckets.values() if len(b)==4]
  if not sets:continue
  assert len({r['params'] for r in records})==1
  for seed,b in buckets.items():
   assert len({r['train_order_sha256'] for r in records if r['seed']==seed and r['steps']==step})==1
  def avg(name):return np.stack([b[name] for b in sets]).astype(float).mean(0)
  first=avg('A1')-avg('B1');second=avg('A8')-avg('B8')
  idx=np.random.default_rng(7461).integers(len(first),size=(20000,len(first)))
  for name,z in [('natural_A_minus_B',first),('permuted_A_minus_B',second),('interaction',first-second)]:
   lo,hi=np.percentile(z[idx].mean(1),[2.5,97.5],axis=0)
   rows.append(dict(step=step,name=name,seeds=len(sets),nbooks=len(first),dbpb=z[:,0].mean(),bpb_lo=lo[0],bpb_hi=hi[0],dacc=100*z[:,1].mean(),acc_lo=100*lo[1],acc_hi=100*hi[1]))
 if rows:
  with open(OUT/'contrasts.csv','w') as stream:
   w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':
 from collections import defaultdict
 for seed in map(int,sys.argv[1:]):
  for mode,d in [('A',1),('B',1),('A',8),('B',8)]:
   unit(mode,d,seed,1000);aggregate()
 aggregate()
