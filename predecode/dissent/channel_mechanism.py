"""Descriptive post-hoc diagnostics. True channel identities available only here."""
from channels import *
from collections import defaultdict
from functools import lru_cache

@lru_cache(maxsize=1)
def source_kernels():
 with np.load('../data/e5/massive_e5.npz') as z:X=z['en_dose']
 return list(c.channels(c.corr(X)))
def spectrum(A):
 # A is a positive semidefinite correlation kernel, with unit diagonal.
 eig=np.linalg.eigvalsh(A.astype('d'))
 assert eig.min()>-1e-4 and abs(eig.sum()-len(A))<1e-2
 # Participation ratio and leading eigenvalue share of total variance.
 return eig.sum()**2/np.sum(eig**2),eig[-1]/eig.sum(),np.sum(eig[-8:])/eig.sum()
def probe(a,b,seeds):
 # a,b are independent local kernels. The true common ordering, used only
 # as a diagnostic, tells us which channel positions can act as anchors.
 A=c.standardize(a);B=c.standardize(b)
 T=A@B.T
 diag=T.diagonal().copy()
 np.fill_diagonal(T,-np.inf)
 gap=diag-T.max(1)
 out=dict(row_cosine=diag.mean(),all_columns_margin=gap.mean(),all_columns_rank1=(gap>0).mean())
 for k in (4,16,64):
  top=[]
  for order in seeds:
   f=order[k:];cols=order[:k]
   X=c.normalize(A[np.ix_(f,cols)])
   Y=c.normalize(B[np.ix_(f,cols)])
   top.append(((X@Y.T).argmax(1)==np.arange(len(f))).mean())
  out[f'known{k}_rank1']=np.mean(top)
 for who,ker in (('source',a),('target',b)):
  rank,top,first=spectrum(ker)
  out[who+'_rank']=rank;out[who+'_top1']=top;out[who+'_top8']=first
 return out
def one(e,l,cond):
 X,U,_,_,perm,meta=matching_inputs(e,l,cond)
 A=source_kernels();B=list(c.channels(c.corr(U)))
 q=np.argsort(perm)
 seeds=[np.random.default_rng(s).permutation(D) for s in range(430,438)]
 out=[]
 path=DEST/(l+'_'+cond+'.npz')
 with np.load(path) as z:
  assert np.array_equal(perm,z['permutation'])
  for level,a,b in zip(('raw','mid','fine'),A,B):
   result=probe(a,b[np.ix_(q,q)],seeds)
   row=dict(language=l,condition=cond,kernel=level,channel_recovery=float((perm[z['map_'+level]]==np.arange(D)).mean()),**result)
   out.append(row)
 return out
def main(conds):
 rows=[]
 with np.load('../data/e5/massive_e5.npz') as e:
  for cond in conds:
   for l in LANGS:rows.extend(one(e,l,cond))
 summary=[]
 for cond in conds:
  for k in ('raw','mid','fine'):
   group=[v for v in rows if v['condition']==cond and v['kernel']==k]
   fields=[q for q in group[0] if q not in ('condition','language','kernel')]
   r=dict(condition=cond,kernel=k,n_languages=len(group),**{f:np.mean([z[f] for z in group]) for f in fields})
   print(cond,k,{f:round(r[f],4) for f in fields},flush=True);summary.append(r)
 suffix='' if tuple(conds)==('full','small','noise') else '_subset'
 dump('channel_mechanism'+suffix,summary);dump('channel_mechanism_by_language'+suffix,rows)
if __name__=='__main__':main(sys.argv[1:] or ['full','small','noise'])
