"""Neural channel intervention with unpaired English and target-language calibrations."""
from publication import draws
from official import *
from summarize import dump
from scipy.spatial.distance import cdist
from collections import Counter
import covariance as c
DEST=Path('results/channels');DEST.mkdir(exist_ok=True,parents=True)
TASKS=('massive','intents')
CONDITIONS=('full','strict','small','noise')
D=384
def canon(s):return ' '.join(re.sub(r'[^\w]+',' ',s.lower()).split())
def graph_maps(K,H,seed):
 # Raw correlations are the only two data-bearing inputs. No IDs or lengths.
 assert K.shape==H.shape==(D,D)
 assert np.allclose(np.diag(K),1,atol=2e-5) and np.allclose(np.diag(H),1,atol=2e-5)
 for method in ('coarse','raw','mid','fine'):
  for step,P in c.algo(K,H,method,20,trace=(method=='coarse')):
   if step==20:yield method,c.mapping(P)
   elif step==0:yield 'initializer',c.mapping(P)
 j=np.random.default_rng(seed).permutation(D)
 yield 'scramble',c.mapping(next(c.algo(K[np.ix_(j,j)],H,'coarse',20))[1])
 yield 'degree',linear_sum_assignment(cdist(np.sort(K,1),np.sort(H,1),'sqeuclidean'))[1]
 P=c.sink(1.7*c.seeds([K],[H])[0])
 for i in range(20):P=c.sink(c.unit(K@P@H.T)*4,20)
 yield 'gw_scaled',c.mapping(P)
def marginals(X,Y):
 # Additional information is deliberately accessible only to these controls.
 for name,q in [('marginal',np.linspace(.005,.995,41)),('marginal_dense',np.linspace(0,1,min(len(X),len(Y))))]:
  A=np.quantile(X,q,axis=0).T;B=np.quantile(Y,q,axis=0).T
  yield name,linear_sum_assignment(cdist(A,B,'sqeuclidean'))[1]
def kernel(Z):return (.5+.5*Z)**16
@functools.lru_cache(maxsize=1)
def train_head():
 raw=np.load('../data/e5/massive_e5.npz')
 X,ids=raw['en_dose'],raw['en_dose_ids']
 hot=[];classes=[]
 for task in TASKS:
  d=label_rows('en',task,'train')
  cls=sorted(set(d.values()));k={c:j for j,c in enumerate(cls)}
  classes.append(cls)
  hot.append(np.eye(len(cls),dtype='float32')[[k[d[i]] for i in ids]])
 W=solve(kernel(X@X.T)+.1*np.eye(len(X),dtype='float32'),np.hstack(hot),assume_a='pos')
 return W,classes
def classify(T,X,W):
 scores=kernel(T@X.T)@W
 return np.stack([z.argmax(1) for z in np.split(scores,[18],axis=1)]).astype('int16')
def matching_inputs(raw,l,cond):
 X,ids=raw['en_dose'],raw['en_dose_ids']
 U,cal=raw[l+'_train'],raw[l+'_train_ids']
 assert X.shape==U.shape==(1536,D)
 assert len(set(ids))==len(set(cal))==1536 and not np.isin(ids,cal).any()
 local_ids,local=texts(l);en_ids,en=texts('en')
 assert np.array_equal(local_ids,en_ids)
 index={v:i for i,v in enumerate(local_ids)}
 seen=[]
 for corpus in (en,local):
  a={canon(corpus[index[i]]) for i in ids}
  seen.append(np.asarray([canon(corpus[index[i]]) in a for i in cal]))
 en_dupe,local_dupe=seen
 mask=np.ones(len(cal),bool)
 if cond=='strict':
  mask=~(en_dupe|local_dupe)
  assert not en_dupe[mask].any() and not local_dupe[mask].any()
 if cond=='small':mask[512:]=False
 j=LANGS.index(l);seed=731389+71*j
 perm=np.random.default_rng(seed).permutation(D)
 obs=U[mask][:,perm].copy()
 if cond=='noise':
  noise=np.random.default_rng(seed+200000).standard_normal(obs.shape).astype('float32')
  obs+=noise*obs.std(0,keepdims=True)
 fields=dict(source_n=int(len(ids)),target_n=int(mask.sum()),common_ids=0,hidden_en_repeated=int(en_dupe[mask].sum()),hidden_target_repeated=int(local_dupe[mask].sum()),hidden_either_repeated=int((en_dupe|local_dupe)[mask].sum()),seed=seed,noise_std_multiplier=float(cond=='noise'))
 return X,obs,ids,cal[mask],perm,fields
def run_one(raw,l,cond):
 f=DEST/(l+'_'+cond+'.json')
 if f.exists():return
 start=time.process_time()
 X,U,ids,cal,perm,meta=matching_inputs(raw,l,cond)
 A=c.corr(X);B=c.corr(U)
 # The source scramble is independent of the hidden target permutation.
 maps=dict(graph_maps(A,B,meta['seed']+100000))
 maps.update(dict(marginals(X,U)))
 maps.update(connected=np.argsort(perm),broken=np.arange(D))
 # The labels and held-out examples are read only after the maps are frozen.
 W,classes=train_head();T=raw[l+'_test'];j=raw[l+'_test_ids']
 assert len(set(j))==len(j)==2974 and not ((set(ids)|set(cal))&set(j))
 z=np.load('results/official/'+l+'_1.0.npz')
 assert np.array_equal(j,z['test']) and np.isin(cal,z['training']).all()
 assert not np.isin(ids,z['training']).any()
 for cls,k in zip(classes,TASKS):assert cls==list(z[k+'_classes'])
 gold=np.stack([z[k+'_truth'] for k in TASKS]);obs=T[:,perm].copy()
 original=classify(T,X,W)
 assert np.array_equal(obs[:,maps['connected']],T)
 store=dict(training=ids,calibration=cal,test=j,permutation=perm,gold=gold,original=original)
 cache={};rows=[]
 for method,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(D))
  key=tuple(pi)
  if key not in cache:cache[key]=classify(obs[:,pi].copy(),X,W)
  pred=cache[key];hit=int((perm[pi]==np.arange(D)).sum())
  store['map_'+method]=pi.astype('int16');store['pred_'+method]=pred
  if method=='connected':assert np.array_equal(pred,original) and hit==D
  for a,task in enumerate(TASKS):
   before=original[a]==gold[a];after=pred[a]==gold[a];agreement=pred[a]==original[a]
   rows.append(dict(language=l,condition=cond,task=task,method=method,**meta,n=len(j),channels=D,correct_channels=hit,channel_fraction=hit/D,correct=int(after.sum()),score=float(after.mean()),equal_original=int(agreement.sum()),original_agreement=float(agreement.mean()),lost=int((before&~after).sum()),gained=int((~before&after).sum()),wrong_changed=int((~agreement&~before&~after).sum()),test_source_common=0,test_calibration_common=0))
 for task in TASKS:
  group=[q for q in rows if q['task']==task]
  scores={q['method']:q['score'] for q in group}
  den=scores['connected']-scores['broken']
  for q in group:q['drop_recovered']=(q['score']-scores['broken'])/den if den else None
 np.savez_compressed(f.with_suffix('.npz'),**store)
 f.write_text(json.dumps(rows,indent=2))
 print(l,cond,meta['target_n'],'cpu',round(time.process_time()-start,1),'channels',{m:int((perm[p]==np.arange(D)).sum()) for m,p in maps.items()},'coarse',[round(r['score'],4) for r in rows if r['method']=='coarse'],flush=True)
def aggregate():
 rows=[]
 for f in sorted(DEST.glob('*.json')):rows.extend(json.loads(f.read_text()))
 dump('channel_rows',rows);table=[];checks=[];timeline=[]
 for cond in CONDITIONS:
  g=[r for r in rows if r['condition']==cond]
  if not g:continue
  langs=sorted(set(x['language'] for x in g))
  for l in langs:
   a=next(x for x in g if x['language']==l)
   checks.append({k:a[k] for k in ('language','condition','seed','source_n','target_n','common_ids','hidden_en_repeated','hidden_target_repeated','hidden_either_repeated','noise_std_multiplier','test_source_common','test_calibration_common')})
  for task in TASKS:
   block=[]
   for m in sorted(set(r['method'] for r in g)):
    data=[r for r in g if r['task']==task and r['method']==m]
    assert len(data)==len(langs)
    rec=dict(condition=cond,task=task,method=m,languages=len(langs))
    for k in ('n','channels','correct_channels','correct','equal_original','gained','lost','wrong_changed'):rec[k]=sum(r[k] for r in data)
    rec.update(score=rec['correct']/rec['n'],channel_fraction=rec['correct_channels']/rec['channels'],original_agreement=rec['equal_original']/rec['n'],perfect_languages=sum(x['correct_channels']==D for x in data),min_channel_fraction=min(x['channel_fraction'] for x in data),max_channel_fraction=max(x['channel_fraction'] for x in data))
    block.append(rec)
   scores={x['method']:x['score'] for x in block}
   for r in block:
    r['drop_recovered']=(r['score']-scores['broken'])/(scores['connected']-scores['broken'])
    assert r['correct']==round(scores['connected']*r['n'])-r['lost']+r['gained']
   table.extend(block)
   print(cond,task,len(langs),{r['method']:(round(100*r['channel_fraction'],2),round(100*r['score'],2),round(100*r['original_agreement'],2)) for r in block},flush=True)
  for l in LANGS:
   data=[x for x in g if x['method']=='coarse' and x['language']==l]
   if not data:continue
   timeline.append(dict(condition=cond,language=l,correct_channels=data[0]['correct_channels'],target_n=data[0]['target_n'],**{x['task']:x['score'] for x in data},**{x['task']+'_agreement':x['original_agreement'] for x in data}))
 dump('channel_summary',table);dump('channel_splits',checks);dump('channel_by_language',timeline)
if __name__=='__main__':
 flags=sys.argv[1:] or list(CONDITIONS)
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as raw:
   for cond in CONDITIONS:
    if cond not in flags:continue
    for l in LANGS:run_one(raw,l,cond)
    aggregate()
 else:aggregate()
