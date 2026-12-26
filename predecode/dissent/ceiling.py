"""Optimistic ambiguity controls and class preservation of false alignments."""
from official import *
from summarize import dump
from collections import Counter,defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
NATIVE='ru zh-CN ja ar ko tr pl hi he id'.split()
def canonical(s):
 return ' '.join(re.sub(r'[^\w]+',' ',s.lower()).split())
def bound(x,y,u,v):
 # An oracle knows all group-pair frequencies but cannot distinguish identical
 # elements within a group after independent uniform shuffling.
 key_x=dict(zip(u,x));key_y=dict(zip(v,y));shared=set(u)&set(v)
 a=Counter(x);b=Counter(y)
 pairs=Counter((key_x[i],key_y[i]) for i in shared)
 lmax=defaultdict(float);rmax=defaultdict(float)
 for (l,r),c in pairs.items():
  lmax[l]=max(lmax[l],c/b[r]);rmax[r]=max(rmax[r],c/a[l])
 left=sum(lmax.values())/len(shared);right=sum(rmax.values())/len(shared)
 return dict(unique_x=len(a),unique_y=len(b),n_groups_shared=len(pairs),left_expected=left,right_expected=right,mean_expected=(left+right)/2)
def closed():
 assert bound('aa','bb',[0,1],[0,1])['mean_expected']==.5
 assert bound('aa','bc',[0,1],[0,1])['mean_expected']==.5
 assert bound('ab','bc',[0,1],[1,0])['mean_expected']==1.
 rows=[]
 for l in LANGS:
  for i in range(3):
   for r in (1.,.8):
    for sp,loader in [('test',datasets),('train',trainpair)]:
     X,Y,u,v=loader(l,i,r)
     for mode in ('raw','graph_text'):
      norm=(lambda z:z) if mode=='raw' else canonical
      d=bound([norm(s) for s in X],[norm(s) for s in Y],u,v)
      rows.append(dict(language=l,cohort=i,overlap=r,split=sp,mode=mode,**d))
 dump('ambiguity_rank',rows)
 for sp in ('test','train'):
  for r in (1.,.8):
   print(sp,r,'group oracle upper expectation',np.mean([z['mean_expected'] for z in rows if z['split']==sp and z['mode']=='graph_text' and z['overlap']==r]),flush=True)
def diagnosis(keys,labels):
 counts=defaultdict(Counter)
 for k,y in zip(keys,labels):counts[k][y]+=1
 ok=sum(max(t.values()) for t in counts.values())
 return dict(unique=len(counts),ambiguous=sum(len(c)>1 for c in counts.values()),max_correct=ok,ceiling=ok/len(labels))
@functools.lru_cache(maxsize=2)
def entrain(task):return label_rows('en',task,'train')
def classify():
 rows=[];transfer=[]
 for l in LANGS:
  train,ids,T=prep_text(l)
  with np.load('results/official/'+l+'_1.0.npz') as z:
   assert np.array_equal(ids,z['test'])
   tx=[train[j] for j in z['training']]
   tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,dtype=np.float32)
   Q=tf.fit(tx).transform(T).tocsr()
   Q.sort_indices();arrays=[]
   for a,b in zip(Q.indptr[:-1],Q.indptr[1:]):
    arrays.append((Q.indices[a:b].tobytes(),Q.data[a:b].tobytes()))
   for task in ('massive','intents'):
    y=z[task+'_truth']
    for mode,keys in [('raw',T),('normalized',[clean(s) for s in T]),('features',arrays)]:
     rows.append(dict(language=l,task=task,mode=mode,n=len(T),**diagnosis(keys,y)))
  for r in (1.,.8):
   with np.load('results/official/'+l+'_'+str(r)+'.npz') as z:
    u=z['training'];v=z['english'];shared=np.isin(u,v)
    for task in ('massive','intents'):
     labels=entrain(task)
     truth=np.array([labels[i] for i in u])
     expected=Counter([labels[i] for i in v])
     for name in ['seed_opt','propagate','shuffled']+(['consensus'] if l in NATIVE else []):
      p=z[name+'_ids'];wrong=(u!=p)&shared
      ok=np.array([labels[i] for i in p])==truth
      data=dict(language=l,task=task,method=name,overlap=r,expected=float(np.mean([expected[y]/len(v) for y in truth])),correct_id=int((p==u).sum()))
      for key,mask in [('all',np.ones(len(u),bool)),('wrong',wrong),('missing',~shared)]:
       data[key+'_n']=int(mask.sum());data[key+'_class_ok']=int(ok[mask].sum())
       data[key+'_class_agreement']=float(ok[mask].mean()) if mask.any() else None
      transfer.append(data)
 dump('ambiguity_classification',rows);dump('label_recovery',transfer)
 table=[]
 for tag,group in [('all16',LANGS),('route10',NATIVE)]:
  for r in (1.,.8):
   for task in ('massive','intents'):
    for name in ['seed_opt','propagate','shuffled']+(['consensus'] if tag=='route10' else []):
     s=[d for d in transfer if d['method']==name and d['overlap']==r and d['task']==task and d['language'] in group]
     data=dict(group=tag,task=task,overlap=r,method=name,expected=float(np.mean([d['expected'] for d in s])),correct_id=sum(d['correct_id'] for d in s))
     for key in ('all','wrong','missing'):
      n=sum(d[key+'_n'] for d in s);num=sum(d[key+'_class_ok'] for d in s)
      data[key+'_n']=n;data[key+'_class_ok']=num;data[key+'_class_agreement']=num/n if n else None
     table.append(data)
     if name=='consensus':print(data,flush=True)
 dump('label_recovery_summary',table)
if __name__=='__main__':classify();closed()
