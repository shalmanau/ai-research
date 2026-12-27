"""Append new public documents to a principal4 archive, with no neural checkpoint."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from retired_search import MAGIC,TOOLS,signature,Text,read_text,combined,pack_index
from compression import Code,pack
from bridge import unit
HEADER=len(MAGIC)+33
PREFIX=MAGIC+bytes([TOOLS.index('principal4')])

def source_rows(doc_ids,docs,original_ids,blob):
 n=len(original_ids)
 if n<1 or n>=len(doc_ids):raise ValueError('append requires both old and new documents')
 if len(set(original_ids))!=n or len(set(doc_ids))!=len(doc_ids):raise ValueError('repeated id')
 if len(blob)!=HEADER+64*n+256 or not blob.startswith(PREFIX):raise ValueError('principal4 file required')
 where={d:i for i,d in enumerate(doc_ids)}
 old=np.array([where[k] for k in original_ids],dtype='i4')
 new=np.flatnonzero(~np.isin(np.arange(len(doc_ids)),old))
 if blob[:HEADER]!=PREFIX+signature(original_ids,[docs[i] for i in old]):
  raise ValueError('old document text or order mismatch')
 data=blob[HEADER:]
 y=Code(n,128,4,'scalar',data).read()
 scales=np.frombuffer(data[-256:],dtype='<f2').astype('d')
 assert np.isfinite(y).all() and (scales>0).all()
 return old,new,y,scales
def solve_mean(tf,old,new,y):
 # Reverse the parenthesization of A_NO (A_OO + 0.1 I)^(-1) Y_O.
 # At no point do we need the all-by-all kernel of the expanded corpus.
 u=tf[old]
 gram=(u@u.T).toarray().astype('d')
 gram[np.diag_indices_from(gram)]+=.1
 fitted=cho_solve(cho_factor(gram,lower=True,check_finite=False),y,check_finite=False)
 estimate=np.empty((len(new),128),dtype='d')
 for i in range(0,len(new),256):
  sl=slice(i,i+256)
  cross=tf[new[sl]]@u.T
  estimate[sl]=cross@fitted
 return estimate

def append(doc_ids,docs,original_ids,blob,geometry=None,extras=False):
 old,new,y,scales=source_rows(doc_ids,docs,original_ids,blob)
 if geometry is None:
  t=Text(docs,[],True)
  geometry=t.tfidf(t.tf)
 estimate=solve_mean(geometry,old,new,y)
 radius=np.linalg.norm(y)/np.sqrt(len(y))
 normalized=unit(estimate)*radius
 fixed=np.rint(normalized/scales)
 saturation=np.count_nonzero(abs(fixed)>7)/fixed.size
 added=pack((np.clip(fixed,-7,7)+7).astype('u1'),4)
 payload=np.empty((len(doc_ids),64),dtype='u1')
 payload[old]=np.frombuffer(blob[HEADER:-256],dtype='u1').reshape(len(old),64)
 payload[new]=np.frombuffer(added,dtype='u1').reshape(len(new),64)
 result=PREFIX+signature(doc_ids,docs)+payload.tobytes()+blob[-256:]
 assert len(result)==len(blob)+64*len(new)
 assert payload[old].tobytes()==blob[HEADER:-256] and result[-256:]==blob[-256:]
 if extras:return result,(old,new,y,estimate,normalized,radius,saturation)
 return result
def freeze(task,key,manifest,dest):
 # Benchmark setup only. The receiver below is a separate process.
 from growth import input_groups,new_rows,training_rows
 base=read_text(Path('corpus')/(task+'_corpus.parquet'))
 docs=list(map(combined,base.values()));ids=list(base);titles=[a[0] for a in base.values()]
 data=dict(docs=docs,doc_ids=ids,titles=titles)
 groups=input_groups(task,data)
 rows=np.flatnonzero(~new_rows(groups,20,184701))
 original=[ids[i] for i in rows];text=[docs[i] for i in rows]
 y=training_rows(task,key,data,rows)
 payload=pack_index(original,text,y,'principal4')
 if manifest.exists() or dest.exists():raise FileExistsError('choose new output files')
 with manifest.open('x') as f:json.dump(original,f)
 with dest.open('xb') as f:f.write(payload)
 print(json.dumps(dict(documents=len(rows),factor_bytes=len(payload),manifest_bytes=manifest.stat().st_size)))
def grow(task,manifest,source,dest):
 base=read_text(Path('corpus')/(task+'_corpus.parquet'))
 ids=list(base);docs=list(map(combined,base.values()))
 original=json.loads(manifest.read_text())
 blob=append(ids,docs,original,source.read_bytes())
 with dest.open('xb') as f:f.write(blob)
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules
 print(json.dumps(dict(original=len(original),added=len(ids)-len(original),documents=len(ids),
                      appended_bytes=64*(len(ids)-len(original)),factor_bytes=len(blob))))
def main():
 p=argparse.ArgumentParser(description=__doc__)
 sub=p.add_subparsers(dest='operation',required=True)
 for name in ('freeze','grow'):
  s=sub.add_parser(name)
  s.add_argument('task',choices=('scifact','nfcorpus'))
  s.add_argument('ids',type=Path)
  s.add_argument('original',type=Path)
  if name=='freeze':s.add_argument('--old',choices=('mini','e5'),default='mini')
  else:s.add_argument('grown',type=Path)
 opt=p.parse_args()
 if opt.operation=='freeze':freeze(opt.task,opt.old,opt.ids,opt.original)
 else:grow(opt.task,opt.ids,opt.original,opt.grown)
if __name__=='__main__':main()
