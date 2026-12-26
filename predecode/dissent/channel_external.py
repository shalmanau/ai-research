"""One fixed E5 decoder for unknown coordinate order in six new service languages."""
from channel_shift import *
from channel_pooled import text_sets,sentences,select_rows,cases as downstream,SIX
import repair_order
EXTERNAL=Path('results/channel_external')
EXTERNAL.mkdir(exist_ok=True,parents=True)
NEW=('tha','ell','vie','ukr','bel','pes')
assert set(NEW)==set(SIX) and not set(NEW)&set(LANGMAP.values())
def splits(text,lang,source):
 used=set()
 for j,l in enumerate(NEW):
  idx=np.random.default_rng(509723+43*j).permutation(np.flatnonzero(lang==l))
  allowed=select_rows(idx,text,source|used,True)
  chosen=allowed[:512]
  spellings={w for i in chosen for w in text[i]}
  assert len(spellings)==2*len(chosen)
  assert not source&spellings and not used&spellings
  used.update(spellings)
  stats=dict(language=l,candidates=len(idx),eligible=len(allowed),selected=len(chosen),source_overlap=len(source&spellings),distinct=len(spellings))
  yield l,chosen,spellings,stats
def match(K,H,seed):
 s=Solver(K,H);a=spectral(K);b=spectral(H)
 order,_,_,L,P=propose(s,a,b,'abs_ratio',8)
 public=repair_order.align(K,H,'ratios')
 assert np.array_equal(public['order'],order)
 shift=np.random.default_rng(seed).permutation(D)
 out={'ratios':order,'raw_pair':propose(s,a,b,'abs_raw',8)[0],
      'cost':c.mapping(L),'initial':c.mapping(P),'mid':s.prior(0.),
      'scrambled':propose(s,a,b,'abs_ratio',8,shift)[0]}
 for i,tag in enumerate(('ratio2','ratio3')):
  x=feature(a,'abs_ratio')[i];y=feature(b,'abs_ratio')[i]
  out[tag]=s.prior(-8*(x[:,None]-y[None,:])**2)
 left=repair_order.weak_prior(K)[0];right=repair_order.weak_prior(H)[0]
 out['weak2']=s.prior(-2*(left[:,None]-right[None,:])**2)
 return out,public
def test_predictions(eval_data,Khead,p,choices):
 X,W=Khead;result={m:[] for m in choices}
 for l,T,orig,gold in eval_data:
  obs=T[:,p].copy()
  cache={tuple(np.arange(D)):orig}
  for name,pi in choices.items():
   code=tuple(p[pi])
   if code==tuple(np.arange(D)):assert np.array_equal(obs[:,pi],T)
   if code not in cache:cache[code]=classify(obs[:,pi].copy(),X,W)
   result[name].append(cache[code])
 return result
def run():
 choice=json.loads(Path('results/channel_shift_choice.json').read_text())
 assert choice['method']==['abs_ratio',8]
 tatmeta=json.loads((TAT/'tatoeba_e5.json').read_text())
 assert tatmeta['weights']==json.loads(Path('../data/e5/massive_e5.json').read_text())['weights']
 with np.load(TAT/'tatoeba_e5.npz') as tat:text,lang,rows,Z=sentences(tatmeta,tat)
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose_ids'];test=e['en_test_ids'] if 'en_test_ids' in e.files else e['ru_test_ids']
  source,queries=text_sets(train,test)
  X=e['en_dose'];K=c.corr(X)
  eval_data=None
  for j,(l,ix,words,stats) in enumerate(splits(text,lang,source)):
   path=EXTERNAL/(l+'.npz')
   if path.exists():continue
   start=time.process_time()
   seed=910117+73*j;p=np.random.default_rng(seed).permutation(D)
   H=c.corr(Z[ix][:,p].copy())
   rec=dict(training=train,target_rows=rows[ix],permutation=p,test=test,languages=np.asarray(LANGS))
   selections={'broken':np.arange(D),'original':np.argsort(p)}
   for prec in ['F32','F16']:
    G,J=(K,H) if prec=='F32' else (K.astype('e').astype('f'),H.astype('e').astype('f'))
    maps,api=match(G,J,seed+100)
    for name in ['fit','passes_assignment','source_gap','target_gap']:stats[prec+'_'+name]=api[name]
    for m,pi in maps.items():
     code=prec+'_'+m;rec['map_'+code]=pi.astype('int16')
     if m in ('mid','ratios'):selections[code]=pi
   # Only now read model test inputs, class labels and training readout.
   if eval_data is None:
    data={name:e[name+'_test'] for name in LANGS}
    eval_data=list(downstream(e,test,data))
    W=train_head()[0]
   assert [row[0] for row in eval_data]==LANGS
   results=test_predictions(eval_data,(X,W),p,selections)
   seen=words|source
   rec['fresh']=np.asarray([[x not in seen and y not in seen for x,y in zip(queries[t],queries['en'])] for t in LANGS])
   rec['gold']=np.stack([item[3] for item in eval_data])
   for name,y in results.items():rec['pred_'+name]=np.stack(y)
   rec['meta']=json.dumps(stats)
   np.savez_compressed(path,**rec)
   print(l,len(ix),round(time.process_time()-start,1),{k[4:]:int(sum(p[v]==np.arange(D))) for k,v in rec.items() if k.startswith('map_')},flush=True)
def aggregate():
 sets=[];maps=[];cases=[];tests=[];totals=[];counts=defaultdict(list);tasks=defaultdict(list)
 shared=None
 for j,l in enumerate(NEW):
  path=EXTERNAL/(l+'.npz')
  if not path.exists():continue
  with np.load(path) as raw:z=dict(raw)
  meta=json.loads(str(z['meta']))
  sets.append(meta);p=z['permutation']
  assert list(z['languages'])==LANGS and np.array_equal(p,np.random.default_rng(910117+73*j).permutation(D))
  assert len(set(z['target_rows']))==meta['selected']
  assert len(set(z['training'])|set(z['test']))==1536+2974
  y=z['pred_original'];g=z['gold'];f=z['fresh']
  if shared is None:shared=[z['test'],z['training'],y,g]
  for a,b in zip(shared,[z['test'],z['training'],y,g]):assert np.array_equal(a,b)
  assert y.shape==g.shape==(16,2,2974)
  for m in sorted(v[4:] for v in z if v.startswith('map_')):
   pi=z['map_'+m];assert np.array_equal(np.sort(pi),np.arange(D))
   hits=int(sum(p[pi]==np.arange(D)))
   maps.append(dict(calibration=l,method=m,hits=hits,channels=D))
   counts[m].append(hits)
   if hits==D and 'pred_'+m in z:assert np.array_equal(z['pred_'+m],y)
  for m in sorted(v[5:] for v in z if v.startswith('pred_')):
   pr=z['pred_'+m]
   for i,t in enumerate(TASKS):
    ok=pr[:,i]==g[:,i];same=pr[:,i]==y[:,i]
    values=dict(n=ok.size,correct=int(ok.sum()),same=int(same.sum()),fresh=int(f.sum()),fresh_correct=int(ok[f].sum()),fresh_same=int(same[f].sum()))
    tests.append(dict(calibration=l,method=m,task=t,**values,accuracy=ok.mean(),agreement=same.mean()))
    tasks[m,t].append(values)
    for k,target in enumerate(LANGS):
     cases.append(dict(calibration=l,language=target,method=m,task=t,n=len(ok[k]),correct=int(ok[k].sum()),same=int(same[k].sum()),fresh=int(f[k].sum()),fresh_correct=int(ok[k,f[k]].sum())))
 summary=[]
 for m,v in sorted(counts.items()):
  item=dict(method=m,maps=len(v),hits=sum(v),channels=D*len(v),rate=np.mean(v)/D,perfect=sum(x==D for x in v))
  summary.append(item);print(m,item['hits'],item['channels'],item['perfect'])
 for (m,t),block in sorted(tasks.items()):
  total={key:sum(r[key] for r in block) for key in block[0]}
  totals.append(dict(method=m,task=t,maps=len(block),**total,accuracy=total['correct']/total['n'],agreement=total['same']/total['n'],fresh_accuracy=total['fresh_correct']/total['fresh']))
 dump('channel_external_splits',sets);dump('channel_external_maps',maps);dump('channel_external_summary',summary)
 dump('channel_external_tests',tests);dump('channel_external_tasks',totals);dump('channel_external_cases',cases)
if __name__=='__main__':
 if 'aggregate' not in sys.argv:run()
 aggregate()
