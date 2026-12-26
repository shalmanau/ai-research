"""One resident Kaggle client, to avoid repeated CLI startups during training."""
from kaggle import api
import os,subprocess,re,sys,time
from pathlib import Path
targets=list(sys.argv[1:])
assert all(re.fullmatch('[a-z0-9]+',x) for x in targets)
while targets:
    for name in list(targets):
        try:
            slug=os.environ['RESEARCH_USER']+'/bridge-read-'+name+'-26'
            response=api.kernels_status(slug)
            state=str(response.status).split('.')[-1]
            print(name,state,time.strftime('%T'),flush=True)
            with open('logs/'+name+'.txt','a') as f:print(time.strftime('%F %T'),state,file=f)
            if state in ('COMPLETE','ERROR','CANCEL','CANCELLED'):
                subprocess.run([sys.executable,'src/operate.py',name,'output'])
                targets.remove(name)
        except Exception as e:print(name,type(e).__name__,flush=True)
    time.sleep(46)
