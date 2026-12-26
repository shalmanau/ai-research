"""Measure reference retrieval on additional questions. No vectors saved."""
import gc,time,sys,resource
import numpy as np
from pathlib import Path
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from embedding import LM,encode,models_or_fail
from judge import load_corpus
from bridge import Z

def run(task):
 base,questions,gold,meta,fields=split(task)
 t=Text(base['docs'],questions,True)
 path=ROOT/f'{task}_reference.npz'
 _,bank=load_corpus(task,256)
 trial=Evaluation(base['doc_ids'],gold,fields,meta)
 for key in ('mini','e5'):
  models_or_fail(Path('../cache'),key,False)
  lm=LM(key)
  ids=np.arange(0,len(base['queries']),max(len(base['queries'])//12,1))[:12]
  extra=[base['queries'][j] for j in ids]
  before=time.process_time()
  out=encode(lm,dict(docs=[],queries=questions+extra),256)
  elapsed=time.process_time()-before
  vecs=out['queries']
  maxerr=float(np.max(np.linalg.norm(bank[key]['queries'][ids]-vecs[-len(extra):],axis=1)))
  assert maxerr<1.e-4
  meta[key]=dict(compare_n=len(extra),max_l2=maxerr,cpu=elapsed,tokens=int(out['used'][:-len(extra)].sum()),
                 truncated=int(np.count_nonzero(out['lengths'][:-len(extra)]>256)))
  for i in range(0,len(questions),CHUNK):
   j=min(len(questions),i+CHUNK)
   scores=vecs[i:j]@bank[key]['docs'].T
   trial.add(key+'_hybrid',Z(t.b[i:j])+Z(scores),i)
   trial.add(key+'_dense',scores,i)
  print(task,key,meta[key],'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
  del lm,out,vecs
  gc.collect()
 trial.write(path)
if __name__=='__main__':
 ROOT.mkdir(exist_ok=True)
 for task in sys.argv[1:] or TASKS:
  if not (ROOT/f'{task}_reference.npz').exists():run(task)
