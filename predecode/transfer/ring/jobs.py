"""One worker, one intra-op thread. No job resubmission when a final checkpoint exists."""
from train import *
from contextlib import redirect_stdout
def one(mode,seed,steps=1000):
 rate=.15;lr=.004
 if mode=='mlm40':rate=.40
 if mode=='mlm25':rate=.25
 run=f'{mode}_{seed}'
 if steps!=1000:run+='_long'
 stem=Path('cache/ring')/f'{run}_{steps}.pt'
 if stem.exists():
  print('present',run,flush=True)
  return
 title='mlm' if mode in ('mlm40','mlm25') else mode
 args=argparse.Namespace(mode=title,run=run,seed=seed,steps=steps,save='250,500' if steps==1000 else '1000,2000',rate=rate,n=64,width=64,heads=4,layers=3,batch=12,lr=lr,dev=40)
 print('starting',run,flush=True)
 from evaluate import check
 example=Small(title)
 print('preflight',run,check(example),flush=True)
 del example
 with open('results/ring/'+run+'.log','w') as f,redirect_stdout(f):train(args)
 print('done',run,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--seeds',type=int,nargs='+',default=[173])
 p.add_argument('--steps',type=int,default=1000)
 p.add_argument('--models',nargs='+',default='binary four ring plain dual mlm ar shift endpoint'.split())
 args=p.parse_args()
 for seed in args.seeds:
  for mode in args.models:one(mode,seed,args.steps)
