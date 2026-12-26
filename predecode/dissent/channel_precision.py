"""Standard partial correlation at the same fine regularization as the original successful solver."""
from channel_select import *
from channel_edge_eval import means,EVAL
EXTRA=Path('results/channel_precision');EXTRA.mkdir(exist_ok=True,parents=True)
def partial(A,lam=.15):
 I=np.eye(len(A))
 Q=c.cho_solve(c.cho_factor(A+lam*I),I)
 sd=Q.diagonal()**.5
 V=-Q/sd[None,:]/sd[:,None];np.fill_diagonal(V,1)
 return V.astype('f')
def run_case(data,l,r):
 path=EXTRA/(l+'_'+r+'.npz')
 if path.exists():return
 z,X,U=load(data,l,r)
 K,H=c.corr(X),c.corr(U)
 # The only two inputs to the regularized partial-correlation solver.
 maps={'partial_fine':single(partial(K),partial(H))}
 assert np.array_equal(partial(K,2.),precision(K))
 if r not in ('small','noise'):maps.update(means(X,U))
 # End matching. The fixed classifier only now receives held-out examples.
 T=data[l+'_test'];perm=z['permutation']
 cache={tuple(np.arange(D)):z['original'],tuple(perm):z['pred_broken']}
 out={k:z[k] for k in ('training','test','gold','original','permutation')}
 for k in ('calibration','massive_training','tat_indices','fresh'):
  if k in z:out[k]=z[k]
 scores={}
 for m,pi in maps.items():
  actual=perm[pi];key=tuple(actual)
  scores[m]=int(sum(actual==np.arange(D)))
  assert np.array_equal(np.sort(actual),np.arange(D))
  if key not in cache:cache[key]=classify(T[:,actual].copy(),X,train_head()[0])
  out['map_'+m]=pi.astype('int16');out['pred_'+m]=cache[key]
 np.savez_compressed(path,**out)
 print(l,r,scores,flush=True)
def results():
 rows=[];summary=[];ci=[];pred={}
 for cond in ALL:
  langs=LANGS if cond in CONDITIONS else list(LANGMAP)
  if not all((EXTRA/(l+'_'+cond+'.npz')).exists() for l in langs):continue
  group=[]
  for l in langs:
   fn=l+'_'+cond+'.npz';z={}
   folders=[DEST if cond in CONDITIONS else DIR,EXTRA,SAVER]
   if cond in ('small','noise'):folders.append(EVAL)
   for path in folders:
    with np.load(path/fn) as f:
     for field in f.files:
      if field in z:assert np.array_equal(z[field],f[field])
      z[field]=f[field]
   for m in ['broken','mean','mean_and_std','marginal_dense','raw','mid','fine','partial','partial_fine','coarse','selected','connected']:
    pi=z['map_'+m]
    hits=int((z['permutation'][pi]==np.arange(D)).sum())
    for i,task in enumerate(TASKS):
     y=z['pred_'+m][i];ok=y==z['gold'][i];eq=y==z['original'][i]
     if hits==D:assert eq.all()
     pred[l,cond,m,task]=ok.astype('f')
     group.append(dict(language=l,condition=cond,task=task,method=m,channels=D,correct_channels=hits,n=len(ok),correct=int(sum(ok)),equal_original=int(sum(eq))))
  rows.extend(group)
  w=draws(2974)
  for t in TASKS:
   desc={}
   for m in sorted(set(r['method'] for r in group)):
    g=[x for x in group if x['task']==t and x['method']==m]
    assert len(g)==len(langs)
    record=dict(condition=cond,task=t,method=m,languages=len(g),perfect_languages=sum(x['correct_channels']==D for x in g))
    for k in ('channels','correct_channels','n','correct','equal_original'):record[k]=sum(x[k] for x in g)
    record.update(fraction=record['correct_channels']/record['channels'],accuracy=record['correct']/record['n'],agreement=record['equal_original']/record['n'])
    desc[m]=round(record['fraction']*100,2)
    summary.append(record)
   for s,b in [('fine','partial_fine'),('mid','partial'),('coarse','partial_fine')]:
    difference=np.stack([pred[l,cond,s,t]-pred[l,cond,b,t] for l in langs])
    lo,hi=np.quantile(w@difference.mean(0),[.025,.975])
    ci.append(dict(condition=cond,task=t,method=s,baseline=b,delta=difference.mean(dtype='d'),low=lo,high=hi,lang_wins=(difference.sum(1)>0).sum(),lang_losses=(difference.sum(1)<0).sum(),draws=len(w)))
   if t==TASKS[0]:print(cond,len(langs),desc,flush=True)
 dump('channel_precision_rows',rows);dump('channel_precision_summary',summary);dump('channel_precision_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:] or list(CONDITIONS)
 with np.load('../data/e5/massive_e5.npz') as data:
  for cond in flags:
   if cond=='aggregate':continue
   assert cond in ALL
   for l in (LANGS if cond in CONDITIONS else LANGMAP):run_case(data,l,cond)
 results()
