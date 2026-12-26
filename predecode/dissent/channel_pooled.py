"""One international embedding service, one hidden order. No local command observations."""
from channel_domains import *
from tat import TLANGS
from repair_order import inspect,BASIC
PDEST=Path('results/channel_pooled');PDEST.mkdir(exist_ok=True,parents=True)
SIX='ell vie tha ukr bel pes'.split()
assert set(SIX).isdisjoint(LANGMAP.values()) and set(SIX)|set(LANGMAP.values())==set(TLANGS)
MAIN=('public20','public6','strict20','strict6','matched14')
def text_sets(ids,test):
 source=set();queries={}
 for l in ['en']+LANGS:
  tr=read_text(l,'train');te=read_text(l,'test')
  source.update(canon(tr[i]) for i in ids)
  queries[l]=[canon(te[i]) for i in test]
 return source,queries
def sentences(meta,z):
 text=[];labels=[];idx=[];target=[]
 for l in TLANGS:
  path=Path('data')/f'tat.{l}.gz'
  assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['langs'][l]['sha']
  rows=[json.loads(line) for line in gzip.open(path,'rt')]
  text.extend((canon(r['sentence1']),canon(r['sentence2'])) for r in rows)
  labels.extend([l]*len(rows));idx.extend(range(len(rows)))
  # Only the target-language vectors are ever loaded.
  x=z[l+'_x'];assert x.shape==(len(rows),D)
  target.append(x)
 assert len(text)==19548
 return text,np.asarray(labels),np.asarray(idx),np.vstack(target)
def select_rows(order,text,source,strict):
 seen=set();keep=[]
 for i in order:
  a,b=text[i]
  if strict and (not a or not b or a==b or a in source or b in source or a in seen or b in seen):continue
  keep.append(i);seen.update((a,b))
 if strict:assert len(seen)==2*len(keep) and not source&seen
 return np.array(keep)
def cohorts(text,labels,source):
 subsets={}
 for j,(key,lang) in enumerate([(20,TLANGS),(6,SIX),(14,list(LANGMAP.values()))]):
  order=np.random.default_rng(413021+j).permutation(np.flatnonzero(np.isin(labels,lang)))
  if key!=14:subsets['public'+str(key)]=order
  subsets['strict'+str(key)]=select_rows(order,text,source,True)
 k=len(subsets['strict6']);assert k<=len(subsets['strict14'])
 subsets['matched14']=subsets['strict14'][:k]
 for name in MAIN:yield name,subsets[name]
 for group,widths in [('strict20',(1536,3072,6144)),('strict6',(1536,3072))]:
  candidates=subsets[group]
  for n in widths:
   for j in range(min(3,len(candidates)//n)):
    yield f'{group}_{n}_{j}',candidates[j*n:(j+1)*n]
def audit(indices,text,labels,source):
 chosen=labels[indices]
 spells=[text[j] for j in indices]
 seen=set(s for row in spells for s in row)
 count=int(sum(bool({a,b}&source) for a,b in spells))
 record=dict(n_target=len(indices),n_languages=len(set(chosen)),shared_test_languages=len(set(chosen)&set(LANGMAP.values())),source_repeated=count,empty_rows=sum(not a or not b for a,b in spells),same_as_english=sum(a==b for a,b in spells),repeated_spellings=2*len(indices)-len(seen),languages=' '.join(sorted(set(chosen))))
 return record,source|seen
def graph(prepared,U):
 source,A=prepared
 H=c.corr(U)
 B=[c.standardize(x) for x in c.channels(H)]
 maps={};report={}
 for m in BASIC+('joint',):
  for step,P in c.algo(source,H,m,steps=20,trace=(m=='coarse')):
   if step not in (0,20):continue
   pi=c.mapping(P)
   tag=m if step==20 else 'initializer'
   maps[tag]=pi;report[tag]=inspect(A,B,pi)
 winner=max(BASIC,key=lambda t:report[t]['fit'])
 maps['selected']=maps[winner];report['selected']=report[winner]
 return maps,report,winner
def cases(raw,keys,T):
 for l in LANGS:
  with np.load(DEST/(l+'_full.npz')) as z:
   assert np.array_equal(keys,z['test']) and np.array_equal(z['test'],raw[l+'_test_ids'])
   assert np.array_equal(z['training'],raw['en_dose_ids'])
   yield l,T[l],z['original'],z['gold']
def predict(raw,T,F,key,perm,maps,spells,queries,cache):
 channels=dict(joint=maps['joint'],selected=maps['selected'],broken=np.arange(D),connected=np.argsort(perm))
 data=dict(test=key,training=raw['en_dose_ids'],languages=np.asarray(LANGS))
 for tag in ['reference','gold','fresh']+['pred_'+s for s in channels]:data[tag]=[]
 for l,t,orig,gold in cases(raw,key,T):
  data['fresh'].append(np.asarray([a not in spells and b not in spells for a,b in zip(queries[l],queries['en'])]))
  data['reference'].append(orig);data['gold'].append(gold)
  obs=t[:,perm].copy()
  for m,pi in channels.items():
   pos=perm[pi];code=(l,tuple(pos))
   if np.array_equal(pos,np.arange(D)):
    assert np.array_equal(obs[:,pi],t)
    y=orig
   else:
    if code not in cache:cache[code]=classify(obs[:,pi].copy(),F,train_head()[0])
    y=cache[code]
   data['pred_'+m].append(y)
 return data
def run():
 meta=json.loads((TAT/'tatoeba_e5.json').read_text())
 assert meta['weights']==json.loads(Path('../data/e5/massive_e5.json').read_text())['weights']
 with np.load(TAT/'tatoeba_e5.npz') as z:text,labels,idx,U=sentences(meta,z)
 with np.load('../data/e5/massive_e5.npz') as e:
  F=e['en_dose'];key=e['ru_test_ids'];ids=e['en_dose_ids']
  assert not set(key)&set(ids)
  targets={l:e[l+'_test'] for l in LANGS}
  K=c.corr(F);prepared=(K,[c.standardize(x) for x in c.channels(K)])
  source,queries=text_sets(ids,key)
  for j,(name,indices) in enumerate(cohorts(text,labels,source)):
   meta,spells=audit(indices,text,labels,source)
   if not name.startswith('public'):assert not any(meta[t] for t in ('source_repeated','empty_rows','same_as_english','repeated_spellings'))
   if '6' in name.split('_')[0]:assert meta['shared_test_languages']==0
   seed=863602+47*j;perm=np.random.default_rng(seed).permutation(D)
   V=U[indices][:,perm].copy();langs=labels[indices]
   cache={}
   for preprocessing in ['pooled','within']:
    file=PDEST/f'{name}_{preprocessing}.npz'
    if file.exists():continue
    W=V.copy()
    if preprocessing=='within':
     for group in np.unique(langs):
      i=langs==group;W[i]-=W[i].mean(0)
    maps,report,winner=graph(prepared,W)
    # End matching. Evaluate one shared map per method and per service.
    wr=dict(cohort=name,preprocessing=preprocessing,seed=seed,selected=winner,**meta)
    store=dict(permutation=perm,tat_language=langs,tat_row=idx[indices])
    hits={}
    for m,pi in maps.items():
     store['map_'+m]=pi.astype('int16')
     hits[m]=int(sum(perm[pi]==np.arange(D)))
    if name in MAIN:store.update(predict(e,targets,F,key,perm,maps,spells,queries,cache))
    store['metadata']=json.dumps(wr);store['diagnostics']=json.dumps(report)
    np.savez_compressed(file,**store)
    print(name,len(indices),preprocessing,winner,hits,flush=True)
def aggregate():
 summary=[];rows=[];results=[];traces={}
 for f in sorted(PDEST.glob('*.npz')):
  with np.load(f) as z:bank=dict(z)
  info=json.loads(str(bank['metadata']));report=json.loads(str(bank['diagnostics']))
  n=info['n_target'];perm=bank['permutation']
  assert len(set(zip(bank['tat_language'],bank['tat_row'])))==n
  assert np.array_equal(perm,np.random.default_rng(info['seed']).permutation(D))
  winner=max(BASIC,key=lambda t:report[t]['fit'])
  assert info['selected']==winner and np.array_equal(bank['map_selected'],bank['map_'+winner])
  traces[info['cohort'],info['preprocessing']]=bank
  for m in report:
   pi=bank['map_'+m];assert np.array_equal(np.sort(pi),np.arange(D))
   count=int(sum(perm[pi]==np.arange(D)))
   summary.append(dict(**info,method=m,channels=D,hits=count,fraction=count/D,**report[m]))
  if info['cohort'] not in MAIN:continue
  assert list(bank['languages'])==LANGS
  gold=bank['gold'];base=bank['reference'];fresh=bank['fresh']
  assert gold.shape==base.shape==(16,2,2974) and fresh.shape==(16,2974)
  assert np.array_equal(bank['pred_connected'],base)
  for method in ('joint','selected','broken','connected'):
   y=bank['pred_'+method]
   if method in ('joint','selected') and np.array_equal(perm[bank['map_'+method]],np.arange(D)):assert np.array_equal(y,base)
   for i,t in enumerate(TASKS):
    ok=y[:,i]==gold[:,i];same=y[:,i]==base[:,i]
    for j,l in enumerate(LANGS):
     rows.append(dict(cohort=info['cohort'],preprocessing=info['preprocessing'],method=method,task=t,language=l,n=len(ok[j]),correct=int(ok[j].sum()),agreement=int(same[j].sum()),fresh_n=int(fresh[j].sum()),fresh_correct=int(ok[j,fresh[j]].sum())))
    results.append(dict(cohort=info['cohort'],preprocessing=info['preprocessing'],method=method,task=t,n=ok.size,correct=int(ok.sum()),agreement=int(same.sum()),fresh_n=int(fresh.sum()),fresh_correct=int(ok[fresh].sum()),accuracy=ok.mean(),original_agreement=same.mean(),fresh_accuracy=ok[fresh].mean()))
 for name,pre in traces:
  if pre!='within':continue
  a=traces[name,'pooled'];b=traces[name,'within']
  for key in ('permutation','tat_row','tat_language'):assert np.array_equal(a[key],b[key])
  if name in MAIN:
   for key in ('reference','test','gold','fresh','pred_broken'):assert np.array_equal(a[key],b[key])
 dump('channel_pooled_maps',summary);dump('channel_pooled_predictions',rows);dump('channel_pooled_tasks',results)
if __name__=='__main__':
 if 'aggregate' not in sys.argv:run()
 aggregate()
