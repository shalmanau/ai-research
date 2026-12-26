"""Public-ID split selection and integrity checks for BEIR."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import pyarrow.parquet as pq, csv,hashlib,re,json

def canon(s):
 return ' '.join(re.findall(r'\w+',s.casefold()))
def qrels(p):
 rows=defaultdict(dict)
 with p.open('rt',encoding='utf-8') as f:
  for row in csv.DictReader(f,delimiter='\t'):
   query,doc,score=row['query-id'],row['corpus-id'],int(row['score'])
   if score<=0:continue
   if doc in rows[query]:assert rows[query][doc]==score
   rows[query][doc]=score
 return dict(rows)
def read_text(p):
 x=pq.read_table(p,columns=['_id','title','text'],use_threads=False).to_pydict()
 ids=[str(v) for v in x['_id']]
 assert len(set(ids))==len(ids)
 return {k:((x['title'][i] or '').strip(),(x['text'][i] or '').strip()) for i,k in enumerate(ids)}
def combined(p):
 return ' '.join(p).strip()
def fetch_data(folder,task):
 def path(s):return folder/(task+'_'+s)
 docs=read_text(path('corpus.parquet'));qt=read_text(path('queries.parquet'))
 tr=qrels(path('train.tsv'));te=qrels(path('test.tsv'))
 assert set(tr)|set(te)<=set(qt)
 for x in (tr,te):
  for q,v in x.items():assert set(v)<=set(docs)
 dt=list(docs)
 t=[k for k in qt if k in te]
 tx={canon(combined(qt[k])) for k in t}
 valid=[k for k in qt if k in tr and k not in te and canon(combined(qt[k])) not in tx]
 r=np.random.default_rng(360173)
 choose=[valid[i] for i in r.permutation(len(valid))[:96]]
 qi=choose+t
 assert len(qi)==len(te)+96 and len(set(qi))==len(qi)
 dx=[combined(docs[k]) for k in dt];qx=[combined(qt[k]) for k in qi]
 assert not any(not a for a in dx+qx)
 dn=[canon(a) for a in dx];doccanon=set(dn)
 y=[tr[k] for k in choose]+[te[k] for k in t]
 meta=dict(documents=len(dx),raw_queries=len(qt),train_qrels_queries=len(tr),test_qrels_queries=len(te),
           train_test_common_ids=len(set(tr)&set(te)),dropped_train=len(tr)-len(valid),
           repeated_docs=len(dn)-len(set(dn)),doc_query_intersection=sum(canon(a) in doccanon for a in qx[96:]),
           repeated_test_queries=len(t)-len(tx),self_qrel_count=sum(k in v for k,v in zip(qi,y)))
 return dict(docs=dx,titles=[docs[k][0] for k in dt],queries=qx,query_ids=qi,doc_ids=dt,qrels=y,audit=meta)
def digest_ids(z):
 return hashlib.sha256(json.dumps(z,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
