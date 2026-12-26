"""Reproduce the observed batch-sensitive change from the one-thread speed run."""
from speed_compare import reference,split,old_docs,Text,Service,pack_index,Z,np,ROOT
from dataset import canon
from experiment import emit_csv
def run():
 task='nfcorpus';key='mini'
 base,q,gold,meta,fields=split(task)
 ref=reference(task,key)['projection']
 train=np.flatnonzero(fields['strata']=='train')
 choose=np.random.default_rng(133729).permutation(train)[:128]
 idx=np.array(sorted(choose,key=lambda j:len(q[j]))).reshape(-1,32)
 ids,docs=base['doc_ids'],base['docs']
 x=old_docs(base,task,256,key)
 lexicon=Text(base['docs'],[],True)
 model=Service(ids,docs,pack_index(ids,docs,x,'projection',lexicon),lexicon)
 bm=Service(ids,docs,pack_index(ids,docs,x,'bm25',lexicon),lexicon)
 rows=[]
 for group in idx:
  raw=[bm.score(q[j]) for j in group]
  b=Z(np.stack([v if v is not None else np.zeros(len(x),dtype='f') for v in raw]))
  s=b+Z((b@model.f)@model.f.T)
  tops=np.argsort(-s,axis=1,kind='stable')[:,:10]
  for i,t in enumerate(tops):
   j=group[i]
   if np.array_equal(t,ref[j]):continue
   for k in np.flatnonzero(t!=ref[j]):
    a,b0=ref[j,k],t[k]
    rows.append(dict(query=j,position=k+1,reference=a,observed=b0,score_gap=float(s[i,b0]-s[i,a]),
                     original_grade=gold[j].get(ids[a],0),observed_grade=gold[j].get(ids[b0],0),
                     same_text=canon(docs[a])==canon(docs[b0])))
 print(len(rows),rows[:3])
 if rows:emit_csv(ROOT/'speed_replay.csv',rows)
if __name__=='__main__':run()
