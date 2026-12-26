"""Measure masked pseudo-likelihood and every target-independent model on the same sequences."""
from train import *
from pathlib import Path
import copy,csv,hashlib
SAVE=Path('results/ring')
def restore(file):
 c=t.load(file,map_location='cpu',weights_only=True)
 m=Small(**c['method'])
 m.load_state_dict(c['weights'])
 return m.eval(),c
@t.no_grad()
def invariant(m,n,seed):
 g=t.Generator().manual_seed(seed)
 x=t.randint(m.V,(1,n),generator=g).expand(n,-1).clone()
 j=t.arange(n)
 y=x.clone();y[j,j]=(x[j,j]+t.randint(1,m.V,(n,),generator=g))%m.V
 if m.mode in ('mlm','mlmrel'):
  x[j,j]=m.V;y[j,j]=m.V
 a=m(x);b=m(y)
 diff=(a-b).abs().amax(-1)
 own=diff.diagonal()
 return float(own.max()),int((own!=0).sum()),int((diff!=0).sum())
def topology(m):
 N=m.N;h=np.eye(N,dtype=bool)
 if m.mode not in ('ring','plain','pyramid','shift','four','binary','reversed','mixed','endpoint','local'):return None
 for layer in m.layers:
  if hasattr(layer,'offsets'):
   a=np.logical_or.reduce([np.roll(np.eye(N,dtype=bool),s,axis=0) for s in layer.offsets])
  else:a=layer.allowed.numpy()
  h=a@h
 h=np.roll(h,1,axis=0)
 return h
def check(m):
 n=m.N;h=topology(m)
 nslot=None
 if h is not None:
  assert not h.diagonal().any()
  nslot=int(h.sum(1).min())
  if m.mode not in ('endpoint','local'):assert np.array_equal(h,~np.eye(n,dtype=bool))
 tests=[invariant(m,n,seed) for seed in (15,58)]
 assert all(x==0 and y==0 for x,y,z in tests),tests
 deliberate=None
 if m.mode=='binary':
  leaky=copy.deepcopy(m)
  leaky.layers[-1].offsets=[0,32]
  assert topology(leaky).all()
  deliberate=invariant(leaky,n,15)
  assert deliberate[1]==n,deliberate
 return dict(reach=nslot,trials=tests,leak_test=deliberate)
@t.no_grad()
def logits(m,x):
 t0=time.process_time();tic=time.perf_counter()
 l=m.pll(x)
 return l,time.process_time()-t0,time.perf_counter()-tic
@t.no_grad()
def evaluate(file,split,limit=None):
 m,c=restore(file)
 meta=check(m)
 X,doc=data(m.N,split)
 X=X[:limit];doc=doc[:limit]
 tag=file.stem+'_'+split+('_'+str(limit) if limit else '')
 output=SAVE/'scores';output.mkdir(exist_ok=True,parents=True)
 cpu=[];wall=[];metrics=[]
 dummy=logits(m,X[:4].long())
 for xb in X.split(16):
  x=xb.long()
  lg,ct,wt=logits(m,x)
  cpu.append(ct);wall.append(wt)
  logp=lg.log_softmax(-1)
  nll=-logp.gather(-1,x.unsqueeze(-1)).squeeze(-1)
  hit=(lg.argmax(-1)==x).float()
  metrics.append(t.stack([nll,hit],-1))
 met=t.cat(metrics).numpy()
 assert np.isfinite(met).all()
 interior=met[:,1:-1]
 row=dict(model=file.stem,docs=int(len(np.unique(doc))),n=int(len(met)*m.N),
   train_seed=c['args']['seed'],updates=c['step'],params=int(sum(p.numel() for p in m.parameters())),
   acc=float(met[:,:,1].mean()),bpb=float(met[:,:,0].mean()/math.log(2)),inner_acc=float(interior[:,:,1].mean()),
   inner_bpb=float(interior[:,:,0].mean()/math.log(2)),cpu_s=sum(cpu),wall_s=sum(wall),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
 print(tag,'bpb',round(row['bpb'],5),'acc',round(row['acc'],5),'cpu',round(row['cpu_s'],2),'wall',round(row['wall_s'],2),'reach',meta['reach'],flush=True)
 np.savez_compressed(output/(tag+'.npz'),metrics=met,docs=doc)
 json.dump(dict(metrics=row,check=meta,host=dict(torch=t.__version__,threads=t.get_num_threads()),args=c['args']),open(output/(tag+'.json'),'w'),indent=2)
 return row
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--split',default='test')
 p.add_argument('--limit',type=int,default=None)
 p.add_argument('--files',nargs='+',required=True)
 p.add_argument('--redo',action='store_true')
 a=p.parse_args()
 for arg in a.files:
  file=Path('cache/ring')/(arg+'.pt')
  tag=file.stem+'_'+a.split+('_'+str(a.limit) if a.limit else '')
  if (SAVE/'scores'/(tag+'.json')).exists() and not a.redo:
   print('already evaluated',tag,flush=True)
   continue
  evaluate(file,a.split,a.limit)
