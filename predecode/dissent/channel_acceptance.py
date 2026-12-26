"""Empirical fixed-order consistency check. Deliberately separate scoring and truth."""
from channel_select import *
from channel_scale import FOLDER,subsets
from collections import defaultdict
RULES=('assignment','row','score','all')
METHODS=('selected',)+CANDIDATES+('initializer',)
def prepare(K):
 return [c.standardize(x) for x in c.channels(K)]
def evidence(A,B,p):
 # Only the two graph transforms and the proposed alignment are available.
 assert np.array_equal(np.sort(p),np.arange(D))
 fit=0.
 for j,(X,U) in enumerate(zip(A,B)):
  Y=U[np.ix_(p,p)]
  fit+=np.sum(X*Y,dtype='d')/(3*D)
  if j==1:
   S=X@Y.T
   r=c.mapping(S);diagonal=S.diagonal().copy()
   gain=np.sum(S[np.arange(D),r]-diagonal,dtype='d')
   np.fill_diagonal(S,-np.inf)
   gaps=diagonal-S.max(1)
   better=int((gaps<=0).sum())
 return dict(assignment=int(np.array_equal(r,np.arange(D))),row=int(better==0),score=int(fit>1/3),all=1,score_value=fit,assignment_gain=gain,changed=int(sum(r!=np.arange(D))),row_conflicts=better,min_gap=gaps.min())
def batch(X,V,z,lang,regime,subset):
 A=prepare(c.corr(X));B=prepare(c.corr(V))
 outcomes={};rows=[]
 for name in METHODS:
  key='local_coarse' if name=='initializer' and regime=='curve' else name
  p=tuple(z['map_'+key])
  if p not in outcomes:outcomes[p]=evidence(A,B,np.asarray(p))
  facts=outcomes[p]
  if facts['row']:assert facts['assignment']
  # Only the evaluator sees the true mapping.
  hits=int((z['permutation'][np.asarray(p)]==np.arange(D)).sum())
  rows.append(dict(language=lang,condition=regime,subset=subset,method=name,size=len(V),channels=D,hits=hits,exact=int(hits==D),**facts))
 return rows
def shape_cases(e,l):
 X=e['en_dose'];Y=e[l+'_train']
 for i,ix in enumerate(subsets()):
  with np.load(FOLDER/f'{l}_{i}.npz') as raw:z=dict(raw)
  assert np.array_equal(z['source'],e['en_dose_ids']) and np.array_equal(z['target'],e[l+'_train_ids'][ix])
  V=Y[ix][:,z['permutation']].copy()
  yield batch(X,V,z,l,'curve',i)
def input_case(e,l,r):
 z,X,V=load(e,l,r)
 with np.load(SAVER/f'{l}_{r}.npz') as f:
  for k in ('training','test','permutation'):assert np.array_equal(f[k],z[k])
  z['map_selected']=f['map_selected']
 return batch(X,V,z,l,r,-1)
def summarize(rows):
 groups=defaultdict(list)
 for r in rows:
  if r['condition']=='curve':
   tags=['size_'+str(r['size']),'subset_'+str(r['subset']),'all_curve']
   if r['subset'] not in (0,8):tags.append('new_subsets')
  else:tags=[r['condition']]
  for key in tags:groups[key,r['method']].append(r)
 stats=[]
 for (tag,method),block in groups.items():
  for rule in RULES:
   total=len(block);accepted=[r for r in block if r[rule]]
   perfect=sum(x['exact'] for x in block)
   true=sum(x['exact'] for x in accepted)
   wrong=sum(x['channels']-x['hits'] for x in accepted)
   rec=dict(group=tag,method=method,rule=rule,cases=total,exact=perfect,accepted=len(accepted),accepted_correct=true,false_accepted=len(accepted)-true,false_rejected=perfect-true,accepted_precision=true/len(accepted) if accepted else None,coverage=len(accepted)/total,wrong_channels=wrong)
   stats.append(rec)
   if method=='selected' and not tag.startswith('subset_'):
    print(tag,rule,'exact',perfect,'of',total,'accepted',len(accepted),'false',len(accepted)-true,'missed',perfect-true,'bad channels',wrong,flush=True)
 dump('channel_acceptance_rows',rows);dump('channel_acceptance_summary',stats)
def main():
 rows=[]
 with np.load('../data/e5/massive_e5.npz') as e:
  for l in LANGS:
   for b in shape_cases(e,l):rows.extend(b)
   for r in CONDITIONS:rows.extend(input_case(e,l,r))
   print('Completed',l,flush=True)
  if all((SAVER/f'{l}_tat.npz').exists() for l in LANGMAP):
   for l in LANGMAP:
    for r in ['matched','tat']:rows.extend(input_case(e,l,r))
 summarize(rows)
if __name__=='__main__':main()
