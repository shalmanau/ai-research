"""Small offline ledger of published judgments and scores, without IDs or text."""
from reserve import split
from zero import Text
from reserve_tables import ROOT,load,SPLITS
import numpy as np
from pathlib import Path
import base64,json,gc
METHODS=['bm','mini_hybrid','e5_hybrid','mini_projection','e5_projection','mini_principal_4','e5_principal_4','mini_lexical_4','e5_lexical_4']
def code(a,dtype='u1'):
 return base64.b64encode(np.asarray(a,dtype=dtype).tobytes()).decode()
def dataset(task):
 base,q,labels,meta,fields=split(task)
 t=Text(base['docs'],q,True)
 matched=(t.b.max(1)>0)
 where={v:i for i,v in enumerate(base['doc_ids'])}
 truth=[{where[doc]:v for doc,v in row.items()} for row in labels]
 d=1./np.log2(2+np.arange(10))
 ideal=np.array([d[:len(row)].dot(sorted(row.values(),reverse=True)[:10]) for row in truth])
 totals=np.array(list(map(len,truth)))
 assert totals.max()<65536 and min(totals)>0
 by={};labels_by_doc={}
 for name in ('reference','systems','compress'):
  with np.load(ROOT/f'{task}_{name}.npz',allow_pickle=False) as data:
   for key,score,indices in zip(data['names'],data['scores'],data['tops']):
    if key not in METHODS:continue
    grades=np.array([[mapping.get(j,0) for j in top] for mapping,top in zip(truth,indices)])
    assert grades.min()>=0 and grades.max()<256 and np.array_equal(grades,grades.astype('u1'))
    ndcg=(grades@d)/ideal
    counts=np.rint(score[1].astype('d')*totals)
    assert np.max(abs(ndcg-score[0]))<1.e-6
    assert (counts>=0).all() and (counts<=100).all()
    if not key.endswith('_hybrid'):
     assert (ndcg[~matched]==0).all()
     counts[~matched]=0
    by[key]=grades
    labels_by_doc[key]=counts
 result=[]
 for check,part in SPLITS:
  if check!=task:continue
  keep=fields['strata']==part
  n,s,p=load(task,part,'compress_')
  _,_,full=load(task,part)
  limits={}
  for old,new in (('mini','e5'),('e5','mini')):
   for suffix in ('projection','principal_4','lexical_4'):
    key=old+'_'+suffix
    row=(full if suffix=='projection' else p)[key,new+'_hybrid']
    limits[key]=[float(row[k]) for k in ('ndcg','ndcg_lo','ndcg_hi','cluster_lo','cluster_hi')]
  result.append(dict(task=task,part=part,questions=int(n),groups=len(np.unique(fields['cluster'][keep])),size=len(base['docs']),
                     name=('NFCorpus' if task=='nfcorpus' else 'SciFact')+' · '+('остаток train' if part=='train' else 'dev'),
                     grades=code(np.array([by[k][keep] for k in METHODS])),
                     counts=code(np.array([labels_by_doc[k][keep] for k in METHODS])),
                     active=code(matched[keep]),totals=totals[keep].tolist(),ideal=list(np.round(ideal[keep],10)),limits=limits))
 return result
def build():
 datasets=[]
 for task in ('nfcorpus','scifact'):
  datasets.extend(dataset(task));gc.collect()
 raw=json.dumps(dict(methods=METHODS,sets=datasets),ensure_ascii=False,separators=(',',':'))
 template=Path('ledger_template.html').read_text()
 assert template.count('@@PAYLOAD@@')==1
 Path('ledger.html').write_text(template.replace('@@PAYLOAD@@',raw))
 print('Built ledger.html, bytes',Path('ledger.html').stat().st_size)
if __name__=='__main__':build()
