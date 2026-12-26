"""One real CPU, matched lexical work, tokenization and exact sorting. No service APIs."""
import time,resource,gc,sys
from pathlib import Path
import numpy as np
from speed import LM,t
from reserve import split,TASKS,ROOT
from retired_search import Service,pack_index
from zero import Text
from zero_run import old_docs
from bridge import Z
from experiment import emit_csv
BEGIN=time.process_time()
METHODS=('bm','hybrid','projection','principal_4')
def reference(task,key):
 names={}
 for role in ('reference','systems','compress'):
  with np.load(ROOT/f'{task}_{role}.npz',allow_pickle=False) as z:
   for method,top in zip(z['names'],z['tops']):
    if method=='bm':names['bm']=top
    elif method in {key+'_'+k for k in METHODS}:names[method[len(key)+1:]]=top
 assert set(names)==set(METHODS)
 return names
@t.inference_mode()
def measure(task,key,base,q,choose,warm,lexicon):
 names=reference(task,key)
 ids,docs=base['doc_ids'],base['docs']
 x=old_docs(base,task,256,key)
 lm=LM(key)
 prefix='' if key=='mini' else 'query: '
 stop=lm.tok.token_to_id('[SEP]' if key=='mini' else '</s>')
 pad=lm.c['pad_token_id']
 full=Service(ids,docs,pack_index(ids,docs,x,'projection',lexicon),lexicon).f
 small=Service(ids,docs,pack_index(ids,docs,x,'principal4',lexicon),lexicon).f
 bm=Service(ids,docs,pack_index(ids,docs,x,'bm25',lexicon),lexicon)
 def result(which,queries):
  scores=[]
  for text in queries:
   b=bm.score(text)
   scores.append(b if b is not None else np.zeros(len(x),dtype='f'))
  raw=np.stack(scores)
  if which=='bm':values=raw
  else:
   b=Z(raw)
   if which=='hybrid':
    seq=[item.ids for item in lm.tok.encode_batch([prefix+s for s in queries])]
    seq=[row if len(row)<=256 else row[:255]+[stop] for row in seq]
    width=max(map(len,seq))
    tokens=np.full((len(seq),width),pad,dtype='i8')
    mask=np.zeros_like(tokens,dtype='?')
    for j,row in enumerate(seq):
     tokens[j,:len(row)]=row;mask[j,:len(row)]=True
    encoded=lm.forward(t.from_numpy(tokens),t.from_numpy(mask)).numpy()
    neural=encoded@x.T
   else:
    factors=full if which=='projection' else small
    neural=(b@factors)@factors.T
   values=b+Z(neural)
  return np.argsort(-values,axis=1,kind='stable')[:,:10]
 for mode in METHODS:
  result(mode,[q[i] for i in warm])
  result(mode,[q[warm[0]]])
 detail=[];stats=[]
 for batch in (1,32):
  idx=choose.copy() if batch==1 else np.array(sorted(choose,key=lambda j:len(q[j])))
  groups=idx.reshape(-1,batch)
  group_text=[[q[j] for j in g] for g in groups]
  rng=np.random.default_rng(133729+batch)
  all_times=np.empty((2,len(METHODS),3,len(groups)))
  changed=np.zeros((len(METHODS),3,len(groups)),dtype='i4')
  for repeat in range(3):
   for j in rng.permutation(len(groups)):
    group=groups[j];queries=group_text[j]
    for m in rng.permutation(len(METHODS)):
     mode=METHODS[m]
     cpu=time.process_time_ns();wall=time.perf_counter_ns()
     top=result(mode,queries)
     elapsed=(time.perf_counter_ns()-wall)*1.e-6
     spent=(time.process_time_ns()-cpu)*1.e-6
     all_times[:,m,repeat,j]=[spent,elapsed]
     active=int(np.count_nonzero(np.any(top!=names[mode][group],axis=1)))
     changed[m,repeat,j]=active
     detail.append(dict(dataset=task,old=key,batch=batch,method=mode,repeat=repeat,group=j,
                        cpu_ms=round(spent,6),wall_ms=round(elapsed,6),changed=active))
  med=np.median(all_times,axis=2)/batch
  ref=med[0,1]
  for m,method in enumerate(METHODS):
   cpu=med[0,m];wall=med[1,m]
   stats.append(dict(dataset=task,old=key,batch=batch,method=method,queries=len(choose),repeats=3,
                     changed_total=int(changed[m].sum()),cpu_mean_ms=cpu.mean(),cpu_median_ms=np.median(cpu),
                     cpu_p95_ms=np.quantile(cpu,.95),wall_mean_ms=wall.mean(),wall_median_ms=np.median(wall),
                     wall_p95_ms=np.quantile(wall,.95),batch_gain=ref.sum()/cpu.sum(),
                     median_gain=np.median(ref)/np.median(cpu)))
  print(task,key,batch,'changed',int(changed.sum()),'CPU',round(time.process_time()-BEGIN,2),flush=True)
 return detail,stats
def run():
 rows=[];summary=[]
 for task in TASKS:
  base,q,gold,meta,fields=split(task)
  train=np.flatnonzero(fields['strata']=='train')
  random=np.random.default_rng(133729).permutation(train)
  choose=random[:128];warm=random[128:136]
  lexicon=Text(base['docs'],[],True)
  for key in ('mini','e5'):
   measures,info=measure(task,key,base,q,choose,warm,lexicon)
   rows+=measures;summary+=info
   gc.collect()
 emit_csv(ROOT/'speed_trials.csv',rows)
 emit_csv(ROOT/'speed.csv',summary)
if __name__=='__main__':run()
