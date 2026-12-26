"""Recompute ranks from compressed-factor outputs, then compare fixed controls."""
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from reserve_eval import read,sample_weights
from experiment import emit_csv
import json,time,sys,gc
import numpy as np
START=time.process_time()

def compare(task):
 base,q,gold,meta,fields=split(task)
 scores,tops,audits=read(task,base,gold,fields,meta,('compress','reference','systems'))
 (ROOT/f'{task}_compress_audit.json').write_text(json.dumps(audits,indent=2))
 pairs=[];summary=[]
 for label in ('train','dev'):
  sel=fields['strata']==label
  if not sel.any():continue
  n=int(sel.sum());cluster=fields['cluster'][sel];groups=len(np.unique(cluster))
  info=dict(task=task,split=label,n=n,groups=groups)
  for key,m in scores.items():
   row=dict(**info,method=key)
   row.update(dict(zip(('ndcg','recall','mrr'),m[:,sel].mean(1))))
   summary.append(row)
  links=[]
  for old,new in (('mini','e5'),('e5','mini')):
   key=lambda k:old+'_'+k
   for kind in ('lexical_4','principal_4','pq_factor','pq_raw','lexical_2','lexical_8','principal_2','principal_8'):
    targets=[key('projection'),new+'_hybrid','bm','lex_L']
    if kind=='lexical_4':
     targets+=[key(k) for k in ('principal_4','principal_32','lexical_32','lexical_8','lexical_2',
                                 'random4_0','random4_1','binary_0','binary_1','pq_factor','pq_raw','L')]
    links.extend((key(kind),k) for k in targets)
  diffs=np.stack([(scores[a][0]-scores[b][0])[sel] for a,b in links])
  lo,hi=np.quantile(diffs@sample_weights(np.arange(n),334655).T,[.025,.975],axis=1)
  cl,ch=np.quantile(diffs@sample_weights(cluster,334656).T,[.025,.975],axis=1)
  for i,(a,b) in enumerate(links):
   d=diffs[i]
   w=np.count_nonzero(d>1.e-7);l=np.count_nonzero(d< -1.e-7)
   pairs.append(dict(**info,a=a,b=b,wins=w,ties=n-w-l,losses=l,ndcg=d.mean(),ndcg_lo=lo[i],ndcg_hi=hi[i],
                     cluster_lo=cl[i],cluster_hi=ch[i],recall=(scores[a][1,sel]-scores[b][1,sel]).mean(),
                     mrr=(scores[a][2,sel]-scores[b][2,sel]).mean()))
 emit_csv(ROOT/f'{task}_compress_pairs.csv',pairs)
 emit_csv(ROOT/f'{task}_compress_summary.csv',summary)
 print(task,len(scores),'methods',len(pairs),'pairs CPU',time.process_time()-START,flush=True)
if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  compare(task);gc.collect()
