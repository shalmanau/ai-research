"""Blind map selection with one known partial-correlation control. See channel_select.md."""
from channels import *
from channel_domains import DIR,TAT,LANGMAP
SAVER=Path('results/channel_select')
SAVER.mkdir(exist_ok=True,parents=True)
CANDIDATES=('coarse','raw','mid','fine')
ALL=CONDITIONS+('matched','tat')
def precision(K):
 # The usual regularized partial correlation. Diagonal set to 1, ignored later.
 I=np.eye(len(K))
 P=c.cho_solve(c.cho_factor(K+2*I),I)
 z=P.diagonal()**.5
 V=-P/z[None,:]/z[:,None]
 np.fill_diagonal(V,1)
 return V.astype('f')
def single(a,b):
 # Same exact kernel loop as raw. Avoid computing unused residual kernels
 # of a partial correlation matrix, which need not be positive semidefinite.
 v=c.seeds([a],[b])[0]
 A=c.standardize(a);B=c.standardize(b)
 p=c.sink(v)
 for i in range(20):
  u=c.normscore(A@p@B.T)
  p=c.sink((u+.42*v)*min(4,2+i*.5))
 return c.mapping(p)
def score_only(K,H,proposals):
 a=[c.standardize(x) for x in c.channels(K)]
 b=[c.standardize(x) for x in c.channels(H)]
 scores={}
 for name in CANDIDATES:
  pi=proposals[name]
  assert np.array_equal(np.sort(pi),np.arange(len(K)))
  scores[name]=float(np.mean([np.sum(G*J[np.ix_(pi,pi)],dtype='d')/len(G) for G,J in zip(a,b)]))
 chosen=max(CANDIDATES,key=scores.get)
 return chosen,scores
def load(raw,l,cond):
 tag=l+'_'+cond+'.npz'
 if cond in CONDITIONS:
  with np.load(DEST/tag) as f:z=dict(f)
  X,U,ids,cal,perm,meta=matching_inputs(raw,l,cond)
  assert np.array_equal(z['calibration'],cal)
 else:
  with np.load(DIR/tag) as f:z=dict(f)
  X,V,ids,cal,perm,meta=matching_inputs(raw,l,'full')
  if cond=='matched':
   ptr={j:i for i,j in enumerate(cal)}
   U=V[[ptr[i] for i in z['massive_training']]]
  else:
   with np.load(TAT/'tatoeba_e5.npz') as data:U=data[LANGMAP[l]+'_x'][z['tat_indices']][:,perm].copy()
 assert np.array_equal(z['training'],ids) and np.array_equal(z['permutation'],perm)
 return z,X,U
def one(raw,l,cond):
 stem=SAVER/(l+'_'+cond)
 if stem.with_suffix('.json').exists():return
 start=time.process_time();z,X,U=load(raw,l,cond);K=c.corr(X);H=c.corr(U)
 # The two unlabelled correlations and the four proposals are the only
 # quantities passed to the selector.
 maps={name:z['map_'+name] for name in CANDIDATES}
 winner,scores=score_only(K,H,maps)
 if cond=='full' and l=='de':
  # Verify solver equivalence without relying on aligned labels.
  assert np.array_equal(single(K,H),maps['raw'])
  assert np.array_equal(single(list(c.channels(K))[1],list(c.channels(H))[1]),maps['mid'])
 maps.update(selected=maps[winner],partial=single(precision(K),precision(H)))
 # Evaluation begins here.
 T=raw[l+'_test'];perm=z['permutation'];gold=z['gold'];orig=z['original']
 assert np.array_equal(z['test'],raw[l+'_test_ids'])
 obs=T[:,perm].copy()
 data={k:z[k] for k in ('training','test','gold','original','permutation')};rows=[]
 for k in ('calibration','massive_training','tat_indices','fresh'):
  if k in z:data[k]=z[k]
 best=max(sum(perm[maps[m]]==np.arange(D)) for m in CANDIDATES)
 for name,pi in maps.items():
  hits=int((perm[pi]==np.arange(D)).sum())
  if name=='selected':y=z['pred_'+winner]
  elif name=='partial':
   if hits==D:y=orig
   else:y=classify(obs[:,pi].copy(),X,train_head()[0])
  else:y=z['pred_'+name]
  if hits==D:assert np.array_equal(y,orig)
  data['map_'+name]=pi;data['pred_'+name]=y
  for i,t in enumerate(TASKS):
   before=orig[i]==gold[i];good=y[i]==gold[i];equal=y[i]==orig[i]
   rows.append(dict(language=l,condition=cond,target_n=len(U),method=name,task=t,selected=winner,**{'fit_'+a:scores[a] for a in CANDIDATES},best_channels_among_four=int(best),correct_channels=hits,channels=D,n=len(good),correct=int(good.sum()),equal_original=int(equal.sum()),original_correct=int(before.sum()),broken_correct=int((z['pred_broken'][i]==gold[i]).sum()),lost=int((before&~good).sum()),gained=int((~before&good).sum()),wrong_changed=int((~before&~good&~equal).sum())))
 np.savez_compressed(stem.with_suffix('.npz'),**data)
 stem.with_suffix('.json').write_text(json.dumps(rows,indent=2))
 print(l,cond,winner,round(scores[winner],3),{r['method']:r['correct_channels'] for r in rows if r['task']=='massive'},'cpu',round(time.process_time()-start,1),flush=True)
def report():
 rows=[];accuracy={};summary=[];ci=[]
 for f in sorted(SAVER.glob('*.json')):
  g=json.loads(f.read_text())
  with np.load(f.with_suffix('.npz')) as file:z=dict(file)
  for r in g:
   l,a,t,m=(r[k] for k in ('language','condition','task','method'))
   k=TASKS.index(t)
   y=z['pred_'+m][k];pi=z['map_'+m]
   if m=='selected':
    assert np.array_equal(y,z['pred_'+r['selected']][k])
    assert np.array_equal(pi,z['map_'+r['selected']])
    assert r['selected']==max(CANDIDATES,key=lambda u:r['fit_'+u])
   ok=y==z['gold'][k]
   assert ok.sum()==r['correct']==r['original_correct']-r['lost']+r['gained']
   assert (y==z['original'][k]).sum()==r['equal_original']==len(y)-r['gained']-r['lost']-r['wrong_changed']
   assert (z['permutation'][pi]==np.arange(D)).sum()==r['correct_channels']
   accuracy[a,l,t,m]=ok.astype('f')
  rows.extend(g)
 dump('channel_selector_rows',rows)
 w=draws(2974)
 for cond in ALL:
  langs=sorted(set(x['language'] for x in rows if x['condition']==cond))
  if not langs:continue
  for t in TASKS:
   block=[]
   ref=np.stack([accuracy[cond,l,t,'selected'] for l in langs])
   for m in CANDIDATES+('selected','partial'):
    g=[x for x in rows if x['condition']==cond and x['task']==t and x['method']==m]
    assert len(g)==len(langs)
    r=dict(condition=cond,task=t,method=m,languages=len(g),perfect_languages=sum(x['correct_channels']==D for x in g),best_achievable_perfect=sum(x['best_channels_among_four']==D for x in g))
    fields=('channels','correct_channels','best_channels_among_four','correct','n','equal_original','gained','lost','wrong_changed','original_correct','broken_correct')
    for k in fields:r[k]=sum(x[k] for x in g)
    r.update(channel_fraction=r['correct_channels']/r['channels'],accuracy=r['correct']/r['n'],agreement=r['equal_original']/r['n'],recovered=(r['correct']-r['broken_correct'])/(r['original_correct']-r['broken_correct']))
    block.append(r)
    pred=np.stack([accuracy[cond,l,t,m] for l in langs]);d=ref-pred
    lo,hi=np.quantile(w@d.mean(0),[.025,.975])
    ci.append(dict(condition=cond,task=t,comparison='selected_minus_'+m,languages=len(g),delta=d.mean(dtype='d'),low=lo,high=hi,lang_wins=(d.sum(1)>0).sum(),lang_ties=(d.sum(1)==0).sum(),lang_losses=(d.sum(1)<0).sum(),draws=len(w)))
   summary.extend(block)
   print(cond,t,len(langs),{q['method']:(round(q['channel_fraction']*100,2),round(q['accuracy']*100,2)) for q in block},flush=True)
 dump('channel_selector_summary',summary);dump('channel_selector_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:] or ALL
 with np.load('../data/e5/massive_e5.npz') as raw:
  for cond in flags:
   if cond=='report':continue
   assert cond in ALL
   for l in (LANGS if cond in CONDITIONS else LANGMAP):one(raw,l,cond)
 report()
