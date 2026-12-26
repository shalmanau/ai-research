"""Measure and verify a single-query implementation using serialized data only."""
import numpy as np
from pathlib import Path
import time,sys,gc
from retired_search import Service,pack_index,TOOLS
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from reserve_eval import read
from zero_run import old_docs
from experiment import emit_csv
START=time.process_time()

def benchmark(task):
 base,q,gold,meta,fields=split(task)
 scores,tops,audits=read(task,base,gold,fields,meta,('compress','reference','systems'))
 docs=base['docs'];ids=base['doc_ids']
 t0=time.process_time()
 lexicon=Text(docs,[],True)
 text_cpu=time.process_time()-t0
 logs=[]
 for old in ('mini','e5'):
  x=old_docs(base,task,256,old)
  for mode in TOOLS:
   if mode=='bm25' and old=='e5':continue
   name=dict(bm25='bm',projection=old+'_projection',graph=old+'_L',lexical4=old+'_lexical_4',principal4=old+'_principal_4')[mode]
   start=time.process_time()
   export=pack_index(ids,docs,x,mode,lexicon)
   fit=time.process_time()-start
   start=time.process_time()
   service=Service(ids,docs,export,lexicon)
   load=time.process_time()-start
   assert service.search('zzzznonexistenttermqxqm398')==[]
   assert service.mode==mode
   dur=[];gaps=[];changed=0;miss=0
   distances=[]
   gains=np.zeros(len(q));decay=1./np.log2(2+np.arange(10))
   for j,query in enumerate(q):
    begin=time.process_time_ns()
    s=service.score(query)
    if s is None:
     miss+=1
     continue
    idx=np.argsort(-s,kind='stable')[:10]
    dur.append((time.process_time_ns()-begin)*1.e-6)
    expected=tops[name][j]
    gap=float(np.max(abs(s[idx]-s[expected])))
    gaps.append(gap)
    changed+=int(not np.array_equal(idx,expected))
    y=gold[j]
    gain=np.array([y.get(ids[k],0) for k in idx])
    gains[j]=(gain@decay)/(decay[:len(y)]@sorted(y.values(),reverse=True)[:10])
   assert max(gaps)<2.e-4
   diff=gains-scores[name][0]
   record=dict(task=task,old=old if mode!='bm25' else '',mode=mode,n=len(q),matched=len(dur),no_overlap=miss,
               changed=changed,max_score_gap=max(gaps),ndcg=float(gains.mean()),ndcg_original=float(scores[name][0].mean()),
               changed_ndcg=int(np.count_nonzero(abs(diff)>1.e-6)),max_ndcg_gap=np.max(abs(diff)),prep_text_cpu=text_cpu,
               export_cpu=fit,restore_cpu=load,median_cpu_ms=np.median(dur),mean_cpu_ms=np.mean(dur),p95_cpu_ms=np.quantile(dur,.95),
               old_f32_bytes=len(x)*384*4,file_bytes=service.file_bytes,bytes_per_doc=service.file_bytes/len(x),
               live_array_bytes=service.extra_bytes,postings_csr_bytes=service.base_bytes)
   logs.append(record)
   print(task,old,mode,changed,'changed',miss,'out of vocab','max',max(gaps),'CPU',round(time.process_time()-START,2),flush=True)
   del service,export
  del x
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules
 emit_csv(ROOT/f'{task}_service.csv',logs)
if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  benchmark(task);gc.collect()
