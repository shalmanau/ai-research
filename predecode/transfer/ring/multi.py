from train import *
from contextlib import redirect_stdout
for mode in sys.argv[1:]:
 run=mode+'_173'
 args=argparse.Namespace(mode=mode,run=run,seed=173,steps=1000,save='250,500',rate=.15,n=64,width=64,heads=4,layers=3,batch=12,lr=.004,dev=40)
 print('starting',run,flush=True)
 with open('results/ring/'+run+'.log','w') as f,redirect_stdout(f):train(args)
