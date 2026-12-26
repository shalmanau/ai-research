"""Fixed and train-selected comparisons. The fitting module receives only paid anchors."""
import time,os
START=time.process_time()
from pathlib import Path
import numpy as np
from bridge import QueryPrior,select,Z,rr,bm25,unit,mixture_tmc,FACTORS
from judge import PART,Judgments,load_corpus
import csv,json,sys,hashlib,gc
ROOT=Path('results')
def guard():
 if time.process_time()-START>float(os.environ.get('INDEX_SECONDS','1e9')):
  print('Reached CPU allocation at a complete result boundary.',flush=True)
  raise SystemExit(25)
VIEWS={'u10a':(10,444091,False),'u10b':(10,444092,False),'u10c':(10,444093,False),
       'fps10':(10,444091,True),'u02':(2,444091,False),'u20':(20,444091,False)}
WEIGHT=(0,.25,.5,.75,1)
def emit_csv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def tune(judge,variants,b,return_params=False):
 # Inputs consist of the first PART rows only, i.e. train. Test scores are not passed.
 assert b.shape[0]==PART
 best=(-np.inf,None,None)
 for key,d in variants:
  assert d.shape==b.shape
  for w in WEIGHT:
   if w==0 and best[0]>-np.inf:continue
   v=judge.training((1-w)*b+w*d)
   if v>best[0]:best=v,key,w
 return best

def control_grid(judge,b,a,c):
 # Unconstrained choice over simple lexical, projected lexical and pure dense combinations.
 assert len(b)==len(a)==len(c)==PART
 best=(-np.inf,None,None)
 for i in range(11):
  for j in range(11-i):
   s=judge.training((10-i-j)*b+i*a+j*c)
   if s>best[0]:best=s,i,j
 return best

class Trial:
 def __init__(self,out,base,judge,view,bm):
  self.path=out/f'{base}_{view}'
  self.judge=judge;self.name=base;self.view=view
  self.b=Z(bm);self.rb=rr(bm)
  self.summary=[];self.detail=[];self.docs=[];self.extra={}
 def add(self,name,s,setting='',train=None):
  result,top=self.judge.test(s)
  self.summary.append(dict(name=name,setting=str(setting),n=len(top),ndcg=result[0].mean(),recall=result[1].mean(),mrr=result[2].mean(),
                           tuned_train='' if train is None else float(train)))
  self.detail.append(result.astype('f'));self.docs.append(top.astype('u2'))
 def add_combo(self,name,s,full=True,weights=False):
  self.add(name,s)
  z=Z(s)
  self.add(name+'+bm',z+self.b)
  if full:self.add(name+'+rrf',rr(s)+self.rb)
  if weights:
   val,_,w=tune(self.judge,[(name,z[:PART])],self.b[:PART])
   self.add(name+'+tuned',w*z+(1-w)*self.b,'w='+str(w),val)
 def save(self):
  names=np.array([r['name'] for r in self.summary])
  assert len(names)==len(set(names))
  emit_csv(self.path.with_suffix('.csv'),self.summary)
  temp=self.path.with_suffix('.stage.npz')
  np.savez_compressed(temp,names=names,metrics=np.array(self.detail),top10=np.array(self.docs),**self.extra)
  temp.replace(self.path.with_suffix('.npz'))
  print(self.name,self.view,'scored',len(names),'CPU',round(time.process_time()-START,2),flush=True)

def tune_anchor(t,fit):
 b=t.b;z=Z
 # Only train rows appear in the selection function. Evaluate selected settings after fit.
 rng=slice(0,PART)
 def candidates(kind):
  for f in FACTORS:
   if kind=='posterior':
    for g in FACTORS:
     q=fit.old_queries(f,g,rng)[2]
     yield (f,g),z(q@fit.X.T)
   elif kind=='ridge_score':
    q=fit.old_queries(1.,f,rng)[1]
    yield (1.,f),z(q@fit.X.T)
   else:yield f,z(fit.direct(centered=True,l=f,rows=rng))
 for label in ('posterior','ridge_score','ridge_query'):
  val,key,w=tune(t.judge,candidates(label),b[rng])
  if label=='ridge_query':v=fit.direct(centered=True,l=key)
  else:v=fit.old_queries(*key)[2 if label=='posterior' else 1]@fit.X.T
  t.add(label+'+tuned',w*z(v)+(1-w)*b,'reg='+str(key)+', w='+str(w),val)
 a,c,_=fit.scores()
 za,zc=z(a),z(c)
 val,i,j=control_grid(t.judge,b[rng],za[rng],zc[rng])
 t.add('sum+tuned',(10-i-j)*b+i*za+j*zc,f'weights={10-i-j}/{i}/{j}',val)

def common(t,p,q,old_query,new_corpus,title):
 # Reference evaluations. None of old_query or new_corpus is used by AnchorFit.
 t.add('bm25',t.b)
 t.add('bm25_title',title)
 t.add_combo('update',q@new_corpus.T,weights=True)
 t.add_combo('old',old_query@p.old.T,weights=True)
 t.add_combo('incompatible',q@p.old.T,full=False)
 t.add_combo('rocchio',p.rocchio@p.old.T,weights=True)
 t.add_combo('rocchio_centered',(p.rocchio-p.old.mean(0))@p.old.T)
 t.add_combo('prior',p.sparse_projection())
 val,k,w=tune(t.judge,((f,Z(p.z0[f][:PART]@p.X.T)) for f in FACTORS),t.b[:PART])
 t.add('prior+tuned',w*Z(p.z0[k]@p.X.T)+(1-w)*t.b,f'reg={k}, w={w}',val)
 t.save()

def paired(t,p,q,a,paid,used):
 t.extra.update(anchors=a.astype('u2'),tokens=np.array([used[a].sum(),used[:len(p.X)].sum()],dtype='i8'))
 fit=p.support(a,paid,q)
 z0,c,m=fit.old_queries()
 prior,baseline,posterior=[v@p.X.T for v in (z0,c,m)]
 # Exact identity for the shifted regularizer, checked without materializing query scores on the test data.
 penal=fit.m/p.d
 grad=(m[:3]@fit.U.T-fit.t[:3])@fit.U+penal*(m[:3]-z0[:3])
 assert np.linalg.norm(grad)/max(np.linalg.norm(fit.cross[:3]),1.e-6)<5.e-5
 t.add_combo('posterior',posterior)
 t.add_combo('ridge_score',baseline)
 t.add_combo('sum',Z(prior)+Z(baseline))
 t.add_combo('shuffled',fit.corrupt(),full=False)
 t.add_combo('ridge_query',fit.direct(True))
 t.add_combo('ridge_raw',fit.direct(False),full=False)
 t.add_combo('procrustes',fit.procrustes(False))
 t.add_combo('procrustes_centered',fit.procrustes(True))
 t.add_combo('neighbor',fit.closest(),full=False)
 # Control with a second, partly rebuilt index. In contrast, the principal method never stores replacements.
 for key,dense in [('posterior',m),('ridge',c)]:
  target=mixture_tmc(unit(dense)@p.old.T,fit.S,a)
  t.add_combo('tmc_'+key,target,full=False)
 tune_anchor(t,fit)
 t.save()

def process(task,limit,selection=None,one_direction=None):
 data,bank=load_corpus(task,limit)
 bm=bm25(data['docs'],data['queries'])
 title=bm25([a+' '+b for a,b in zip(data['titles'],data['docs'])],data['queries'])
 judge=Judgments(data['doc_ids'],data['qrels'])
 path=ROOT/f'n{limit}';path.mkdir(parents=True,exist_ok=True)
 document=dict(audit=data['audit'],ids=data['query_ids'],models={k:v['meta'] for k,v in bank.items()})
 (path/(task+'_manifest.json')).write_text(json.dumps(document,indent=2))
 for old,new in (('mini','e5'),('e5','mini')):
  if one_direction and old!=one_direction:continue
  base=task+'_'+old
  q=bank[new]['queries']
  p=QueryPrior(bank[old]['docs'],bm)
  def need(v):return (not selection or v in selection) and not (path/f'{base}_{v}.npz').exists()
  if need('all'):
   guard()
   common(Trial(path,base,judge,'all',bm),p,q,bank[old]['queries'],bank[new]['docs'],title)
  for view,(pct,seed,fps) in VIEWS.items():
   if not need(view):continue
   guard()
   a=select(p.old,pct,seed,fps)
   paid=bank[new]['docs'][a]
   paired(Trial(path,base,judge,view,bm),p,q,a,paid,bank[new]['used'])
   gc.collect()
  del p
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('limit',type=int,choices=(64,256))
 parser.add_argument('--task',choices=('scifact','nfcorpus'))
 parser.add_argument('--old',choices=('mini','e5'))
 parser.add_argument('--selection',nargs='*')
 args=parser.parse_args()
 for task in ([args.task] if args.task else ['scifact','nfcorpus']):
  process(task,args.limit,args.selection,args.old)
