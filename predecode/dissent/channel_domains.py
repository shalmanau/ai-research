"""Cross-domain E5 channel intervention and a separate supervised pair control."""
from channels import *
from pathlib import Path
import gzip,hashlib
import csv
DIR=Path('results/channel_domains')
DIR.mkdir(exist_ok=True,parents=True)
TAT=Path('../data/tatoeba')
LANGMAP=dict(zip('de es ru fr it pt tr ar ja zh-CN ko hi he id'.split(),'deu spa rus fra ita por tur ara jpn cmn kor hin heb ind'.split()))
REF=(4,8,16,32,64,128)

def survey(phrases,source):
 s={canon(v) for v in source}
 return np.array([canon(k) in s for k in phrases],bool)
def read_text(l,sp):
 rows=read('massive',l,sp)
 return {int(a['id']):a['text'] for a in rows}
def source_test(l,Xids,Uids,Tids):
 S=[];U=[];Q=[]
 for lang in (l,'en'):
  tr=read_text(lang,'train');te=read_text(lang,'test')
  S.append([tr[int(i)] for i in Xids])
  U.append([tr[int(i)] for i in Uids])
  Q.append([te[int(i)] for i in Tids])
 return S,U,Q
def load_tat(l,tat):
 code=LANGMAP[l]
 file=Path('data')/f'tat.{code}.gz'
 item=json.loads((TAT/'tatoeba_e5.json').read_text())['langs'][code]
 assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha']
 rows=[json.loads(line) for line in gzip.open(file,'rt')]
 Z=tat[code+'_x']
 assert Z.shape==(len(rows),D) and len(Z)==item['n']
 assert np.allclose((Z**2).sum(1),1.,atol=2e-6)
 return Z,[[r[k].strip() for r in rows] for k in ('sentence1','sentence2')]
def union_dupe(a,b):
 return survey(a[0],b[0])|survey(a[1],b[1])
def select(local,Y,source,query):
 v=union_dupe(local,source);w=union_dupe(Y,source)
 ii=np.flatnonzero(~v);jj=np.flatnonzero(~w)
 n=min(len(ii),len(jj));ii=ii[:n];jj=jj[:n]
 assert n>800
 old=[[row[i] for i in ii] for row in local]
 new=[[row[i] for i in jj] for row in Y]
 assert not union_dupe(old,source).any()
 assert not union_dupe(new,source).any()
 seen=union_dupe(query,source)|union_dupe(query,old)|union_dupe(query,new)
 meta=dict(massive_candidate=len(v),massive_repeated_source=int(v.sum()),tat_candidate=len(w),tat_repeated_source=int(w.sum()),n_target=n,n_source=len(source[0]),n_repeated_query=int(seen.sum()),common_phrases=0)
 return dict(matched=ii,tat=jj),~seen,meta
def score_case(X,T,W,perm,maps,orig,gold,test,keep,meta,labels,cache):
 rows=[];save=dict(original=orig,gold=gold,test=test,permutation=perm,fresh=keep)
 for meth,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(D))
  idx=perm[pi];key=tuple(idx)
  hits=int((idx==np.arange(D)).sum())
  if key not in cache:cache[key]=classify(T[:,idx].copy(),X,W)
  y=cache[key]
  if hits==D:assert np.array_equal(y,orig)
  save['map_'+meth]=np.asarray(pi,dtype='int16');save['pred_'+meth]=y
  for k,task in enumerate(TASKS):
   before=orig[k]==gold[k];ok=y[k]==gold[k];agree=y[k]==orig[k]
   r=dict(**labels,task=task,method=meth,**meta,channels=D,correct_channels=hits,n=len(test),correct=int(sum(ok)),fresh_n=int(sum(keep)),fresh_correct=int(sum(ok&keep)),equal_original=int(sum(agree)),lost=int(sum(before&~ok)),gained=int(sum(ok&~before)),wrong_changed=int(sum(~agree&~before&~ok)))
   assert sum(before)-r['lost']+r['gained']==r['correct']
   assert r['equal_original']+r['lost']+r['gained']+r['wrong_changed']==len(test)
   rows.append(r)
 return rows,save
def context(raw,l):
 X,U,ids,cal,perm,meta=matching_inputs(raw,l,'full')
 test=raw[l+'_test_ids'];T=raw[l+'_test']
 with np.load(DEST/(l+'_full.npz')) as z:
  for name,target in [('training',ids),('test',test),('calibration',cal),('permutation',perm)]:assert np.array_equal(z[name],target)
  orig=z['original'];gold=z['gold'];broken=z['pred_broken']
 cache={tuple(np.arange(D)):orig,tuple(perm):broken}
 return X,U,ids,cal,perm,meta,test,T,orig,gold,cache
def handle_domain(raw,l,tat):
 start=time.process_time()
 if all((DIR/(l+'_'+key+'.json')).exists() for key in ('tat','matched')):return
 X,U,ids,cal,perm,meta,test,T,orig,gold,cache=context(raw,l)
 Z,Y=load_tat(l,tat)
 source,local,query=source_test(l,ids,cal,test)
 parts,keep,info=select(local,Y,source,query)
 K=c.corr(X)
 for name,ix in parts.items():
  path=DIR/(l+'_'+name+'.json')
  if path.exists():continue
  if name=='matched':V=U[ix];code=l
  else:V=Z[ix][:,perm].copy();code=LANGMAP[l]
  maps=dict(graph_maps(K,c.corr(V),meta['seed']+100000))
  maps.update(dict(marginals(X,V)))
  maps.update(connected=np.argsort(perm),broken=np.arange(D))
  result,save=score_case(X,T,train_head()[0],perm,maps,orig,gold,test,keep,info,dict(language=l,condition=name),cache)
  save.update(training=ids,massive_training=cal[parts['matched']],tat_indices=parts['tat'],corpus_code=code)
  np.savez_compressed(path.with_suffix('.npz'),**save)
  path.write_text(json.dumps(result,indent=2))
  print(l,name,len(ix),round(time.process_time()-start,1),{q['method']:q['correct_channels'] for q in result if q['task']=='massive'},flush=True)
def pearson(Z):
 z=Z-Z.mean(0)
 return z/(np.linalg.norm(z,axis=0,keepdims=True).clip(min=1e-8))
def handle_pairs(raw,l):
 path=DIR/(l+'_pairs.json')
 if path.exists():return
 start=time.process_time()
 X,U,ids,cal,perm,meta,test,T,orig,gold,cache=context(raw,l)
 enids=raw['en_train_ids']
 assert set(cal)==set(enids) and not (set(ids)&set(enids))
 pos={int(k):i for i,k in enumerate(enids)}
 A=raw['en_train'][[pos[i] for i in cal[:max(REF)]]]
 maps={}
 for n in REF:
  for tag,k in [('paired_dot',A[:n].T@U[:n]),('paired_corr',pearson(A[:n]).T@pearson(U[:n]))]:
   maps[tag+'_'+str(n)]=linear_sum_assignment(-k)[1]
 result,save=score_case(X,T,train_head()[0],perm,maps,orig,gold,test,np.ones(len(test),bool),{},dict(language=l,condition='pairs'),cache)
 save.update(training=ids,extra_pairs=cal[:max(REF)])
 for q in result:
  q['n_pairs']=int(q['method'].rsplit('_',1)[1])
  q.pop('fresh_n');q.pop('fresh_correct')
 np.savez_compressed(path.with_suffix('.npz'),**save)
 path.write_text(json.dumps(result,indent=2))
 print(l,'pairs',round(time.process_time()-start,1),{q['method']:q['correct_channels'] for q in result if q['task']=='massive'},flush=True)
def report():
 rows=[];maps={};grouped=[]
 for p in sorted(DIR.glob('*.json')):
  with np.load(p.with_suffix('.npz')) as file:z=dict(file)
  local=json.loads(p.read_text())
  for r in local:
   a,b,m,t=(r[k] for k in ('condition','language','method','task'))
   pi=z['map_'+m];Y=z['pred_'+m][TASKS.index(t)]
   ok=Y==z['gold'][TASKS.index(t)];equal=Y==z['original'][TASKS.index(t)]
   assert r['n']==len(ok)==2974 and r['correct']==ok.sum() and equal.sum()==r['equal_original']
   assert np.sum(z['permutation'][pi]==np.arange(D))==r['correct_channels']
   if 'fresh_n' in r:assert z['fresh'].sum()==r['fresh_n'] and ok[z['fresh']].sum()==r['fresh_correct']
   assert not (set(z['training'])&set(z['test']))
   if a=='pairs':assert not(set(z['training'])&set(z['extra_pairs'])) and not(set(z['test'])&set(z['extra_pairs']))
   else:assert not(set(z['training'])&set(z['massive_training'])) and not(set(z['test'])&set(z['massive_training']))
   maps[a,b,m,t]=ok.astype('f')
  rows.extend(local)
 dump('channel_domain_rows',rows)
 for a in ('pairs','matched','tat'):
  block=[r for r in rows if r['condition']==a]
  langs=sorted(set(r['language'] for r in block))
  if not block:continue
  for t in TASKS:
   for m in sorted(set(r['method'] for r in block)):
    g=[r for r in block if r['task']==t and r['method']==m]
    assert len(g)==len(langs)
    rec=dict(condition=a,task=t,method=m,languages=len(g),perfect_languages=sum(x['correct_channels']==D for x in g))
    fields=['channels','correct_channels','n','correct','equal_original','gained','lost','wrong_changed']
    if a!='pairs':fields+=['fresh_n','fresh_correct','n_target','n_source','tat_repeated_source','massive_repeated_source']
    for k in fields:rec[k]=sum(r[k] for r in g)
    rec.update(channel_fraction=rec['correct_channels']/rec['channels'],score=rec['correct']/rec['n'],agreement=rec['equal_original']/rec['n'])
    if a!='pairs':rec['fresh_score']=rec['fresh_correct']/rec['fresh_n']
    grouped.append(rec)
   print(a,t,len(langs),{r['method']:(round(r['channel_fraction']*100,2),round(r['score']*100,2)) for r in grouped if r['condition']==a and r['task']==t},flush=True)
 dump('channel_domain_summary',grouped)
 if not all(('tat',l,'coarse','massive') in maps for l in LANGMAP):return
 w=draws(2974);ci=[]
 for t in TASKS:
  left=np.stack([maps['tat',l,'coarse',t] for l in LANGMAP])
  for a,m in sorted(set((r['condition'],r['method']) for r in rows if r['condition']!='pairs')):
   cmp=np.stack([maps[a,l,m,t] for l in LANGMAP])
   d=left-cmp
   lo,hi=np.quantile(w@d.mean(0),[.025,.975])
   ci.append(dict(task=t,comparison='tat_coarse_minus_'+a+'_'+m,delta=d.mean(dtype='d'),low=lo,high=hi,lang_wins=(d.sum(1)>0).sum(),lang_ties=(d.sum(1)==0).sum(),lang_losses=(d.sum(1)<0).sum(),draws=len(w)))
 dump('channel_domain_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:] or ['domain','pairs']
 if 'domain' in flags:
  with np.load('../data/e5/massive_e5.npz') as raw,np.load(TAT/'tatoeba_e5.npz') as tat:
   for l in LANGMAP:handle_domain(raw,l,tat)
 if 'pairs' in flags:
  with np.load('../data/e5/massive_e5.npz') as raw:
   for l in LANGS:handle_pairs(raw,l)
 report()
