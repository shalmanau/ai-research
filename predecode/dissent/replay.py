"""Fresh reconstruction with no reuse of saved per-batch matching decisions."""
from pathlib import Path
import tempfile,sys,os,argparse
from official import *
HERE=Path(__file__).resolve().parent
def replay(langs,ratios):
 sys.path.insert(0,str(HERE.parent/'anchors'))
 saved=HERE/'results'/'official'
 assert langs and set(langs)<=set(LANGS)
 logs=[]
 with tempfile.TemporaryDirectory() as loc:
  original=Path.cwd()
  try:
   os.chdir(loc)
   import route
   fetch.P=HERE/'data'
   route.D=Path(loc)/'routes';route.D.mkdir(exist_ok=True)
   route.NATIVE=[k for k in route.NATIVE if k in langs]
   root=Path(loc)/'official'
   for r in ratios:
    if route.NATIVE:
     for i in range(3):route.routes(i,r)
    for l in langs:
     process(l,r,root=root,routepath=route.D,checkroute=(l in route.NATIVE))
     key=l+'_'+str(r)+'.npz'
     with np.load(saved/key) as a,np.load(root/key) as b:
      assert set(a.files)==set(b.files)
      changes={k:int((a[k]!=b[k]).sum()) for k in a.files}
      n=sum(a[k].size for k in a.files if k.startswith(('intents_','massive_')) and not k.endswith(('_truth','_classes')))
      out=dict(language=l,overlap=r,decisions=int(n),different={k:v for k,v in changes.items() if v})
      logs.append(out);print(out,flush=True)
  finally:os.chdir(original)
 return logs
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--languages',default='ru',help='Comma separated MASSIVE codes or all.')
 p.add_argument('--partial',action='store_true',help='Include the 410/512 condition.')
 p.add_argument('--strict',action='store_true',help='Require bit-for-bit label replay.')
 args=p.parse_args()
 logs=replay(LANGS if args.languages=='all' else args.languages.split(','),[1.,.8] if args.partial else [1.])
 print('Disagreements',sum(sum(x['different'].values()) for x in logs),flush=True)
 if args.strict:assert not any(k['different'] for k in logs)
