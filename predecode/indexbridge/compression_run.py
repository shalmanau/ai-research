"""Fit compact factors from the retired index. Compression does not access neural APIs."""
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from reserve_score import rows,progress
from zero_run import old_docs
from bridge import Z
from compression import factors,lexical_basis,discarded,codes,score_code
import numpy as np
import hashlib,time,sys,gc
from experiment import emit_csv
def run(task):
 base,q,gold,meta,fields=split(task)
 t=Text(base['docs'],q,True)
 trial=Evaluation(base['doc_ids'],gold,fields,meta)
 costs=[];checks=[]
 for old in ('mini','e5'):
  begin=time.process_time()
  x,y=factors(old_docs(base,task,256,old))
  factor_time=time.process_time()-begin
  begin=time.process_time()
  w,c=lexical_basis(t.y,y)
  vocab_time=time.process_time()-begin
  for k in (64,128,256):
   for label,basis in [('principal',np.eye(384)),('lexical',w)]:
    error,bound=discarded(basis[:,:k],c,y)
    checks.append(dict(task=task,old=old,k=k,basis=label,true_loss=error,bound=bound,
                       total_bound=np.trace(c),total_loss=np.trace((y.T@y)@c)))
   assert checks[-1]['bound']<=checks[-2]['bound']+1.e-8
  intervals=time.process_time()
  for name,code in codes(x,y,w):
   start=time.process_time()
   fitted=start-intervals
   z=code.read()
   if name=='pq_raw':z=factors(z)[1]
   restored=time.process_time()-start
   sample=Z(t.b[:5].astype('d'))
   if name!='pq_raw':
    locked=score_code(code,sample)
    assert np.max(abs(locked-(sample@z)@z.T))<1.e-8
   r0=time.process_time()
   for i,ix in rows(len(q)):
    b=t.b[ix]
    p=(Z(b.astype('d'))@z)@z.T
    trial.add(old+'_'+name,Z(b)+Z(p),i)
   elapsed=time.process_time()-r0
   costs.append(dict(task=task,old=old,method=name,documents=t.n,bytes=len(code.payload),
                     bytes_per_doc=len(code.payload)/t.n,relative_to_f32=len(code.payload)/(384*4*t.n),
                     digest=hashlib.sha256(code.payload).hexdigest(),
                     factor_cpu=factor_time if name!='pq_raw' else 0.,basis_cpu=vocab_time if name.startswith('lexical') else 0.,
                     fit_cpu=fitted,restore_cpu=restored,score_and_evaluate_cpu=elapsed))
   intervals=time.process_time()
  progress(task,old,'packed')
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules
 emit_csv(ROOT/f'{task}_bytes.csv',costs)
 emit_csv(ROOT/f'{task}_bound.csv',checks)
 trial.write(ROOT/f'{task}_compress.npz')
if __name__=='__main__':
 ROOT.mkdir(exist_ok=True)
 for task in sys.argv[1:] or TASKS:
  if not (ROOT/f'{task}_compress.npz').exists():run(task)
