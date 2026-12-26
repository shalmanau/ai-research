"""Use unpaired calibrations to reconnect a truncated, variance-sorted embedding service."""
from compress_shared import *
PARTIAL=Path('results/compression_local');PARTIAL.mkdir(exist_ok=True,parents=True)
def pick():
 rows=list(csv.DictReader(Path('results/compress_dev.csv').open()))
 assert len(rows)==len(ALL)*len(WIDTHS)*len(DEV_LANGS)
 assert set(r['language'] for r in rows)==set(DEV_LANGS)
 assert all(len([r for r in rows if (r['method'],r['language'],int(r['width']))==(m,l,k)])==1 for m in ALL for l in DEV_LANGS for k in WIDTHS)
 count={m:sum(int(r['hits']) for r in rows if r['method']==m) for m in ALL}
 best={name:max(methods,key=count.get) for name,methods in [('graph',PURE),('rank_graph',RANKED)]}
 print('dev match totals',count,'chosen',best,flush=True)
 return best
def fit_maps(X,V,best):
 k=V.shape[1];rank=select(X)
 solver=Partial(c.corr(X),c.corr(V))
 # No target means or standard deviations passed to the primary solvers.
 pg,pl=solver.infer(best['graph'])
 rg,rl=solver.infer(best['rank_graph'],rank_cost(rank,k))
 # A separate, more informative version uses means of the retained target channels.
 pm,ml=solver.infer('mean_mid',mean_cost(X,V))
 return dict(graph=pg,prior=pl,rank_graph=rg,rank_prior=rl,mean_graph=pm,mean_prior=ml,first=np.arange(k),rank=rank[:k])
def case(e,l,k,best):
 file=PARTIAL/f'{l}_{k}.npz'
 if file.exists():
  with np.load(file) as r:
   for name,m in best.items():assert str(r['solver_'+name])==m
  return
 start=time.process_time()
 X,Y=train_case(e,l)
 actual=select(Y)[:k]
 V=Y[:,actual].copy()
 assert np.all(np.diff(V.var(0))<=0)
 maps=fit_maps(X,V,best)
 # End inferred matching. Prepare the intervention, fixed-schema controls and ground truth.
 T,test,gold,original=target_data(e,l)
 known=chosen()[k,'conditional']
 with np.load(DIR/'english.npz') as en:
  assert np.array_equal(en['training'],e['en_dose_ids'])
  fixed=dict(fixed_variance=en['variance'][:k],fixed_chosen=en[known][:k])
 maps['oracle']=actual
 maps.update(fixed)
 data=dict(actual=actual,test=test,gold=gold,original=original,training=e['en_dose_ids'],local=e[l+'_train_ids'],known_schema=known)
 data.update({'solver_'+p:m for p,m in best.items()})
 cache={};W=train_head()[0]
 report={}
 for m,pi in maps.items():
  assert len(pi)==len(set(pi))==k
  # The two fixed English interfaces use the same positions on both sides.
  # All other methods get only the locally selected observations.
  source=pi if m in fixed else actual
  Z=T[:,source].copy()
  rc=Reconstruct(X,pi)
  data['source_'+m]=source
  data['map_'+m]=pi
  report[m]=int(sum(pi==source))
  for mode in ('conditional','mean') if m in ('oracle','rank') else ('conditional',):
   tag=m if mode=='conditional' else m+'_filler'
   key=(tuple(pi),tuple(source),mode)
   if key not in cache:cache[key]=classify(rc.complete(Z,mode),X,W)
   data['pred_'+tag]=cache[key]
 np.savez_compressed(file,**data)
 print(l,k,best,known,round(time.process_time()-start,1),report,flush=True)
def aggregate():
 choices=chosen()
 stats=[];allrows=[];ci=[]
 w=draws(2974)
 for k in WIDTHS:
  seen={};members=defaultdict(list)
  for l in LANGS:
   path=PARTIAL/f'{l}_{k}.npz'
   if not path.exists():continue
   with np.load(path) as f:d=dict(f)
   assert not set(d['training'])&set(d['local']) and not set(d['test'])&(set(d['training'])|set(d['local']))
   assert str(d['known_schema'])==choices[k,'conditional']
   actual=d['actual']
   assert len(set(actual))==k and max(actual)<D
   with np.load(DEST/(l+'_full.npz')) as orig:
    for key in ('training','test','gold','original'):assert np.array_equal(orig[key],d[key])
    assert np.array_equal(orig['calibration'],d['local'])
   for tag in [v[len('pred_'):] for v in d if v.startswith('pred_')]+['original']:
    code=tag.removesuffix('_filler')
    if tag=='original':indices=provided=np.arange(D);pred=d[tag]
    else:
     indices=d['map_'+code];provided=d['source_'+code];pred=d['pred_'+tag]
     assert len(indices)==len(set(indices))==len(provided)==len(set(provided))==k
     if tag.startswith('fixed_'):
      assert np.array_equal(indices,provided)
      band='variance' if tag=='fixed_variance' else choices[k,'conditional']
      shared=filename(k,band)
      if shared.exists():
       with np.load(shared) as b:assert np.array_equal(pred,b['conditional'][LANGS.index(l)])
     else:assert np.array_equal(provided,actual)
     if tag!='oracle_filler' and np.array_equal(indices,actual) and not tag.endswith('_filler'):assert np.array_equal(pred,d['pred_oracle'])
    support=len(set(indices)&set(provided));hits=int(sum(indices==provided));shared_local=len(set(indices)&set(actual))
    for j,t in enumerate(TASKS):
     ok=pred[j]==d['gold'][j];eq=pred[j]==d['original'][j]
     seen[l,t,tag]=ok.astype('f')
     item=dict(language=l,width=k,task=t,method=tag,slots=len(indices),hits=hits,support=support,local_intersection=shared_local,n=len(ok),correct=int(sum(ok)),same=int(sum(eq)),agreement=eq.mean(),accuracy=ok.mean())
     allrows.append(item)
     group='dev2' if l in DEV_LANGS else 'held14'
     members[group,t,tag].append(item)
  for (group,t,tag),g in members.items():
   langs=DEV_LANGS if group=='dev2' else HELD_LANGS
   if len(g)!=len(langs):continue
   rec=dict(group=group,width=k,task=t,method=tag,languages=len(g),perfect_languages=sum(x['hits']==x['slots'] for x in g))
   for key in ('slots','hits','support','local_intersection','n','correct','same'):rec[key]=sum(x[key] for x in g)
   rec.update(exact=rec['hits']/rec['slots'],coverage=rec['support']/rec['slots'],retained_local=rec['local_intersection']/(k*len(g)),accuracy=rec['correct']/rec['n'],agreement=rec['same']/rec['n'])
   stats.append(rec)
   if group=='held14':
    for control in ['rank','oracle','fixed_variance','fixed_chosen','original']:
     if tag==control:continue
     d=np.stack([seen[l,t,tag]-seen[l,t,control] for l in langs])
     a,b=np.quantile(w@d.mean(0),[.025,.975])
     ci.append(dict(width=k,task=t,method=tag,control=control,languages=len(g),delta=d.mean(dtype='d'),low=a,high=b,lang_wins=(d.sum(1)>0).sum(),lang_losses=(d.sum(1)<0).sum(),draws=len(w)))
  for group in ('dev2','held14'):
   for t in TASKS:
    print(k,t,group,{r['method']:(round(r['exact']*100,2),round(r['accuracy']*100,2)) for r in stats if r['group']==group and r['task']==t and r['width']==k},flush=True)
 dump('compress_local_rows',allrows);dump('compress_local_summary',stats)
 if ci:dump('compress_local_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  best=pick()
  with np.load(ARCH) as data:
   for l in DEV_LANGS+HELD_LANGS:
    if 'dev' in flags and l not in DEV_LANGS:continue
    for k in WIDTHS:case(data,l,k,best)
 aggregate()
