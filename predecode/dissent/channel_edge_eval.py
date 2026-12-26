"""Frozen secondary robustness study for 512 or noisy E5 calibration examples."""
from channel_edge_dev import *
from channel_select import SAVER
import csv
EVAL=Path('results/channel_edges');EVAL.mkdir(exist_ok=True,parents=True)
HELD=[l for l in LANGS if l not in DEV]
def choose():
 with open('results/channel_edge_dev.csv') as f:items=list(csv.DictReader(f))
 assert len(items)==len(DEV)*len(REGIMES)*len(TRIALS)
 score={(x['language'],x['condition'],x['method']):int(x['step20']) for x in items}
 cands=[m for m in TRIALS if m not in ('common_mid','joint')]
 key=lambda m:tuple(sum(score[l,r,m] for l in DEV) for r in REGIMES)
 return max(cands,key=key)
def means(X,U):
 # Stronger data access than the pure-correlation intervention.
 a,b=X.mean(0),U.mean(0)
 f=np.empty(D,'int64')
 f[np.argsort(a,kind='stable')]=np.argsort(b,kind='stable')
 g=linear_sum_assignment(cdist(np.column_stack([a,X.std(0)]),np.column_stack([b,U.std(0)]),'sqeuclidean'))[1]
 return dict(mean=f,mean_and_std=g)
def run(raw,l,r,winner):
 f=EVAL/(l+'_'+r+'.npz')
 if f.exists():
  with np.load(f) as z:assert str(z['winner'])==winner
  return
 start=time.process_time()
 X,U,ids,cal,perm,meta=matching_inputs(raw,l,r)
 bank=Bank(c.corr(X),c.corr(U))
 maps={key:bank.final(key) for key in ('joint','common_mid',winner)}
 maps.update(means(X,U))
 # End matching. Reuse exactly the same classifier and recorded split.
 with np.load(DEST/f.name) as file:z=dict(file)
 for k,v in [('training',ids),('calibration',cal),('permutation',perm)]:assert np.array_equal(z[k],v)
 out={k:z[k] for k in ('training','calibration','test','gold','original','permutation')}
 W=train_head()[0];T=raw[l+'_test'];cache={tuple(np.arange(D)):z['original']}
 for m,pi in maps.items():
  actual=perm[pi];key=tuple(actual)
  if key not in cache:cache[key]=classify(T[:,actual].copy(),X,W)
  out['map_'+m]=pi.astype('int16');out['pred_'+m]=cache[key]
 out['winner']=winner
 np.savez_compressed(f,**out)
 print(l,r,round(time.process_time()-start,1),{m:int(sum(perm[pi]==np.arange(D))) for m,pi in maps.items()},flush=True)
def aggregate(winner):
 rows=[];summary=[];maps={};ci=[]
 use_sel=all((SAVER/f'{l}_{r}.npz').exists() for r in REGIMES for l in LANGS)
 print('selector available',use_sel,flush=True)
 for l in LANGS:
  for r in REGIMES:
   name=l+'_'+r+'.npz'
   with np.load(DEST/name) as f:d=dict(f)
   for root in ([EVAL,SAVER] if use_sel else [EVAL]):
    with np.load(root/name) as z:
     for field in ('permutation','training','calibration','test','gold','original'):assert np.array_equal(z[field],d[field])
     for k in z.files:
      if k in d:assert np.array_equal(z[k],d[k])
      d[k]=z[k]
   assert str(d['winner'])==winner
   for m in sorted(k[4:] for k in d if k.startswith('map_')):
    pi=d['map_'+m];perm=d['permutation']
    assert np.array_equal(np.sort(pi),np.arange(D))
    right=int(sum(perm[pi]==np.arange(D)))
    for i,task in enumerate(TASKS):
     pred=d['pred_'+m][i];gold=d['gold'][i];orig=d['original'][i]
     ok=pred==gold;same=orig==pred
     if right==D:assert same.all()
     maps[l,r,m,task]=ok.astype('f')
     rows.append(dict(group='dev2' if l in DEV else 'held14',language=l,condition=r,task=task,method=m,channels=D,correct_channels=right,n=len(ok),correct=int(sum(ok)),equal_original=int(sum(same))))
 dump('channel_edge_rows',rows);w=draws(2974)
 for group,langs in [('dev2',DEV),('held14',HELD)]:
  for r in REGIMES:
   for task in TASKS:
    pool=[x for x in rows if x['group']==group and x['condition']==r and x['task']==task]
    names=sorted({x['method'] for x in pool});view={}
    ref=np.stack([maps[l,r,winner,task] for l in langs])
    for m in names:
     g=[x for x in pool if x['method']==m]
     assert len(g)==len(langs)
     fields=dict(group=group,condition=r,task=task,method=m,proposed=winner,languages=len(g),perfect_languages=sum(x['correct_channels']==D for x in g))
     for k in ('channels','correct_channels','n','correct','equal_original'):fields[k]=sum(x[k] for x in g)
     fields.update(channel_fraction=fields['correct_channels']/fields['channels'],accuracy=fields['correct']/fields['n'],agreement=fields['equal_original']/fields['n'])
     summary.append(fields);view[m]=(round(fields['channel_fraction']*100,2),round(fields['accuracy']*100,2))
     if group=='held14':
      d=ref-np.stack([maps[l,r,m,task] for l in langs]);lo,hi=np.quantile(w@d.mean(0),[.025,.975])
      ci.append(dict(group=group,condition=r,task=task,comparison=winner+'_minus_'+m,languages=len(g),delta=d.mean(dtype='d'),low=lo,high=hi,lang_wins=(d.sum(1)>0).sum(),lang_ties=(d.sum(1)==0).sum(),lang_losses=(d.sum(1)<0).sum(),draws=len(w)))
    print(group,r,task,view,flush=True)
 dump('channel_edge_summary',summary);dump('channel_edge_ci',ci)
if __name__=='__main__':
 winner=choose();print('Selected on dev2',winner,flush=True)
 if 'aggregate' not in sys.argv:
  with np.load('../data/e5/massive_e5.npz') as raw:
   for r in REGIMES:
    for l in list(DEV)+HELD:run(raw,l,r,winner)
 aggregate(winner)
