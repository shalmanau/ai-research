"""Model-independent audit and fixed paired comparisons for the small signed code."""
from reserve import split,ROOT,TASKS
from reserve_eval import read,sample_weights
from experiment import emit_csv
import numpy as np
import sys,json,time,gc
def report(task):
 base,q,gold,meta,fields=split(task)
 data,tops,checks=read(task,base,gold,fields,meta,('residual','reference','systems'))
 (ROOT/f'{task}_residual_audit.json').write_text(json.dumps(checks,indent=2))
 links=[]
 for old,new in (('mini','e5'),('e5','mini')):
  a=lambda k:old+'_'+k
  common=[a('projection'),a('hybrid'),new+'_hybrid','bm','lex_projection','lex_L','background']
  for kind in ('residual','direct','direct_1','direct_4','mean_bg'):
   controls=common[:]
   if kind=='residual':controls.extend(a(k) for k in ('direct','direct_1','direct_4','add','mean_bg','removed','residual_32'))
   links.extend((a(kind),k) for k in controls)
 out=[];result=[]
 for part in ('train','dev'):
  sel=fields['strata']==part
  if not sel.any():continue
  cluster=fields['cluster'][sel];n=int(sel.sum());groups=len(np.unique(cluster))
  info=dict(task=task,split=part,n=n,groups=groups)
  for key,m in data.items():
   out.append(dict(**info,method=key,ndcg=m[0,sel].mean(),recall=m[1,sel].mean(),mrr=m[2,sel].mean()))
  diff=np.stack([(data[a]-data[b])[:,sel] for a,b in links])
  lo,hi=np.quantile(diff[:,0]@sample_weights(np.arange(n),334655).T,[.025,.975],axis=1)
  cl,ch=np.quantile(diff[:,0]@sample_weights(cluster,334656).T,[.025,.975],axis=1)
  for i,(a,b) in enumerate(links):
   d=diff[i]
   w=np.count_nonzero(d[0]>1.e-7);l=np.count_nonzero(d[0]<-1.e-7)
   result.append(dict(**info,a=a,b=b,wins=w,ties=n-w-l,losses=l,ndcg=d[0].mean(),ndcg_lo=lo[i],ndcg_hi=hi[i],
                      cluster_lo=cl[i],cluster_hi=ch[i],recall=d[1].mean(),mrr=d[2].mean()))
 emit_csv(ROOT/f'{task}_residual_summary.csv',out)
 emit_csv(ROOT/f'{task}_residual_pairs.csv',result)
 print(task,len(data),'methods',len(links),'paired controls')
if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  report(task);gc.collect()
