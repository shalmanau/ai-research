"""Cross-model and ordering controls for anonymous sentence retrieval."""
from pathlib import Path
import numpy as np
from blind import pair,latent,evaluate,assignment
from tat import ensure,TLANGS
from summarize import dump
from collections import Counter
import json,gzip,hashlib,time,sys,re
from contextlib import ExitStack
MODELS=('e5','labse','qe')
EXTRA=[(a,b) for a in MODELS for b in MODELS if (a,b) not in [('e5','e5'),('labse','qe'),('qe','labse')]]
REPEAT=['cmn','rus','tha']
WHERE=Path('../data/tatoeba')
OUT=Path('results/tat_hidden_cross');OUT.mkdir(parents=True,exist_ok=True)
ORDER=Path('results/tat_hidden_order');ORDER.mkdir(parents=True,exist_ok=True)
def method(a,b):
 return 'e5_latent' if a==b=='e5' else a+'_'+b
def clean(s):return ' '.join(re.sub(r'[^\w]+',' ',s.lower()).split())
def audit(l):
 with gzip.open('data/tat.'+l+'.gz','rt') as f:raw=[json.loads(line) for line in f]
 x,y=[[clean(r[k]) for r in raw] for k in ['sentence1','sentence2']]
 s,t=Counter(x),Counter(y)
 unique=np.asarray([bool(a and b and s[a]==1 and t[b]==1 and a not in t and b not in s) for a,b in zip(x,y)])
 return unique,dict(language=l,n=len(x),dup_left=len(x)-len(s),dup_right=len(x)-len(t),
    exact_across=sum(a==b for a,b in zip(x,y)),overlap_types=len(s.keys()&t.keys()),unique=int(sum(unique)))
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
 res={m:{x:digest(WHERE/f'tatoeba_{m}.{x}') for x in ('json','npz')} for m in MODELS}
 p=Path('results/tatoeba_receipts.json')
 if p.exists():assert res==json.loads(p.read_text())
 else:p.write_text(json.dumps(res,indent=2)+'\n')
def begin():
 manifest()
 with ExitStack() as stack:
  archive={m:stack.enter_context(np.load(WHERE/f'tatoeba_{m}.npz')) for m in MODELS}
  headers={m:json.loads((WHERE/f'tatoeba_{m}.json').read_text()) for m in MODELS}
  assert len({a['dataset'] for a in headers.values()})==1
  checks=[]
  for l in TLANGS:
   sha=ensure(l)
   _,_,iy,u=pair(l,n=1000,test=True);v=u[iy];n=len(u)
   assert n==(548 if l=='tha' else 1000)
   unique,info=audit(l);a={}
   for m in MODELS:
    f=archive[m];record=headers[m]['langs'][l]
    assert record['sha']==sha and len(unique)==record['n']==n
    direct=f[l]
    assert direct.shape==(5,n) and np.array_equal(np.sort(direct[-1]),np.arange(n))
    assert record['score']==(direct==np.arange(n)).mean(1).round(5).tolist()
    for side in ['left','right']:
     z=f[l+'_'+side]
     assert z.shape==(n,n) and z.dtype==np.dtype('float16') and np.isfinite(z).all()
     assert np.max(abs(z.diagonal()-1))<.002 and np.max(abs(z-z.T))<.002
     info[m+'_'+side+'_sha']=hashlib.sha256(z.tobytes()).hexdigest()
     a[m,side]=z
   checks.append(info)
   yield l,a,sha,u,v,unique
  dump('tatoeba_inventory',checks)
def solve(a,src,tgt,u,v,name,out):
 G=a[src,'left'][np.ix_(u,u)].astype('f')
 H=a[tgt,'right'][np.ix_(v,v)].astype('f')
 W=latent(G,H,mode='squared')
 yield evaluate(name,W,u,v,out)
 yield evaluate(name+'_bijection',assignment(W),u,v,out)
def run():
 for l,data,sha,u,v,unique in begin():
  cases=['main']+(['repeat'] if l in REPEAT else [])
  for case in cases:
   root=OUT if case=='main' else ORDER
   target=root/(l+'.npz')
   if target.exists() and target.with_suffix('.json').exists():continue
   if case=='main':i,j=u,v;combos=EXTRA
   else:
    rng=np.random.default_rng(106091+97*REPEAT.index(l))
    i,j=rng.permutation(len(u)),rng.permutation(len(v))
    combos=[(a,b) for a in MODELS for b in MODELS]
   out={'source':i,'target':j,'unique':unique};rows=[]
   for a,b in combos:
    t=time.process_time();name=method(a,b)
    for result in solve(data,a,b,i,j,name,out):
     rows.append(dict(language=l,sha=sha,**result))
    print(l,case,name,round(time.process_time()-t,1),round(rows[-2]['score'],4),round(rows[-1]['score'],4),flush=True)
   np.savez_compressed(target,**out)
   target.with_suffix('.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':run()
