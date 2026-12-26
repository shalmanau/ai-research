import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from model import *
import argparse,time,sys,json,numpy as np
from pathlib import Path
t.set_num_threads(1);t.set_num_interop_threads(1)
def data(n,tag):
 root=Path('cache')/f'pg{n}'
 return t.as_tensor(np.load(root/(tag+'.npy'))),np.load(root/(tag+'docs.npy'))
def score(m,X):
 m.eval()
 st=time.time()
 pred=t.cat([m.pll(x.long()) for x in X.split(16)])
 loss=F.cross_entropy(pred.flatten(0,1),X.flatten().long(),reduction='none').reshape(X.shape).numpy()
 accuracy=(pred.argmax(-1)==X).numpy()
 return dict(bpb=float(loss.mean()/math.log(2)),acc=accuracy.mean().item(),step_sec=round(time.time()-st,3)),loss,accuracy
def train(args):
 mode=args.mode;seed=args.seed
 t.manual_seed(seed)
 gen=t.Generator().manual_seed(seed+137)
 maskgen=t.Generator().manual_seed(seed+259)
 tr,_=data(args.n,'train')
 dev,devdoc=data(args.n,'dev')
 net=Small(mode,N=args.n,D=args.width,H=args.heads,L=args.layers)
 print('net',net.kwargs,'params',sum(p.numel() for p in net.parameters()),flush=True)
 start=time.time()
 opt=t.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.03,foreach=True)
 run=Path('cache')/'ring';run.mkdir(exist_ok=True,parents=True)
 sm=0.;last=0;snap_time=0
 for i in range(1,args.steps+1):
  net.train();lr=args.lr*min(1,i/40)
  for g in opt.param_groups:g['lr']=lr
  x=tr[t.randint(len(tr),(args.batch,),generator=gen)].long()
  opt.zero_grad(set_to_none=True)
  loss=net.loss(x,args.rate,maskgen)
  loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step();sm+=loss.item()
  if i in (1,10,50,100,args.steps) or i%250==0:
   print('step',i,'bpb',round(sm/(i-last)/math.log(2),4),'sec',round(time.time()-start-snap_time,2),flush=True)
   last=i;sm=0.
  if i in set(map(int,args.save.split(','))) or i==args.steps:
   t0=time.time();fn=run/f'{args.run}_{i}.pt'
   t.save(dict(method=net.kwargs,args=vars(args),weights=net.state_dict(),step=i),fn)
   met,_,_=score(net,dev[:args.dev])
   print('dev',i,met,flush=True)
   snap_time+=time.time()-t0
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('mode');p.add_argument('run')
 p.add_argument('--seed',type=int,default=173)
 p.add_argument('--steps',type=int,default=1000)
 p.add_argument('--save',default='250,500')
 p.add_argument('--rate',type=float,default=.15)
 p.add_argument('--n',type=int,default=64)
 p.add_argument('--width',type=int,default=64)
 p.add_argument('--heads',type=int,default=4)
 p.add_argument('--layers',type=int,default=3)
 p.add_argument('--batch',type=int,default=12)
 p.add_argument('--lr',type=float,default=.004)
 p.add_argument('--dev',type=int,default=40)
 train(p.parse_args())
