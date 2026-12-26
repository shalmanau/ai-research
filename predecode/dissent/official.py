"""Public-split replication. Run from dissent/ or set fetch.P from a parent job."""
import functools
from blind import *
import fetch
fetch.tasks['intents']=('mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/{s}/{l}.json.gz',[])
@functools.lru_cache(maxsize=24)
def texts(lang):
 data=read('massive',lang,'train')
 ids=np.array([int(a['id']) for a in data])
 assert len(np.unique(ids))==len(ids)
 return ids,[a['text'] for a in data]
def trainpair(l,i,r=1.):
 """Returns independently permuted texts and IDs on each side. Never passes labels."""
 idsx,xx=texts(l);idsy,yy=texts('en')
 assert np.array_equal(idsx,idsy)
 assert i in (0,1,2) and r in (1.,.8)
 base=np.random.default_rng(36571).permutation(len(yy))
 n_common=int(round(512*r));s=base[i*512:(i+1)*512]
 u=s.copy();v=np.r_[s[:n_common],base[1536+i*103:1536+(i+1)*103][:512-n_common]]
 a=np.random.default_rng(1712+i).permutation(u)
 b=np.random.default_rng(5996+i).permutation(v)
 assert np.isin(idsx[a],idsy[b]).sum()==n_common
 return [xx[k] for k in a],[yy[k] for k in b],idsx[a],idsy[b]
from scipy.linalg import solve
def label_rows(l,task,split):
 d=read(task,l,split)
 return {int(a['id']):a['label'] for a in d}
def fit(X,Y):
 from sklearn.feature_extraction.text import TfidfVectorizer
 tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,dtype=np.float32)
 C=tf.fit_transform(X)
 K=(C@C.T).toarray()
 coef=solve(K+.25*np.eye(len(K),dtype='float32'),Y,assume_a='pos')
 return tf,C.T@coef
def prep_text(l):
 ids,tr=texts(l);X={int(i):s for i,s in zip(ids,tr)}
 assert len(X)==len(ids)
 D=read('massive',l,'test')
 j=np.array([int(a['id']) for a in D]);target=[a['text'] for a in D]
 assert not np.isin(j,ids).any()
 return X,j,target
def clean(s):return ' '.join(s.casefold().split())
def classify(l,u,pred_ids,english_ids,extra=None):
 """Compute all public test predictions for a fixed inferred label mapping."""
 u=np.asarray(u,dtype=int);v=np.asarray(english_ids,dtype=int)
 assert len(np.unique(u))==len(u)==len(np.unique(v))==len(v)==1536
 maps={'propagate':np.asarray(pred_ids,dtype=int)}
 if extra:maps.update(extra)
 assert all(len(q)==len(u) and np.isin(q,v).all() for q in maps.values())
 X,uid,Y=prep_text(l);en,eid,enY=prep_text('en');assert np.array_equal(uid,eid)
 # Evaluate exact copy controls without removing examples from the headline score.
 known={clean(X[i]) for i in u};knowe={clean(en[i]) for i in v}
 dupe1=np.array([clean(q) in known for q in Y]);dupe2=np.array([clean(q) in knowe for q in enY])
 fresh=~(dupe1|dupe2)
 maps['shuffled']=np.random.default_rng(1160).permutation(v)
 maps['oracle']=u
 maps['lexical']=v
 # True labels of the source-language text are used for diagnostics only.
 data={};labels=[];spans=[]
 for task in ('massive','intents'):
  d=label_rows('en',task,'train')
  actual=label_rows(l,task,'test')
  assert actual==label_rows('en',task,'test')
  traincls=sorted(set(d.values()));k={c:i for i,c in enumerate(traincls)}
  T=np.eye(len(k),dtype='float32')
  lookup=lambda q:T[[k[d[i]] for i in q]]
  data[task]=(traincls,np.array([k[actual[i]] for i in uid],dtype='int16'),lookup(v).mean(0))
  for method,indices in maps.items():
   labels.append(lookup(indices));spans.append((method,task))
 # Numerical solver sees independent right-hand sides, never mixing columns.
 out={}
 for lexical in [False,True]:
  chosen=[i for i,(method,task) in enumerate(spans) if (method=='lexical')==lexical]
  ys=np.concatenate([labels[i] for i in chosen],axis=1)
  tx=[en[i] for i in v] if lexical else [X[i] for i in u]
  tf,coef=fit(tx,ys)
  z=tf.transform(Y)@coef
  off=0
  for i in chosen:
   d=labels[i].shape[1]
   out[spans[i]]=z[:,off:off+d];off+=d
  assert off==z.shape[1]
 rows=[]
 stow=dict(test=uid,training=u,english=v,dupe_native=dupe1,dupe_en=dupe2)
 for method,indices in maps.items():stow[method+'_ids']=np.asarray(indices)
 for task,(cls,y,pop) in data.items():
  stow[task+'_truth']=y;stow[task+'_classes']=np.array(cls)
  out['majority',task]=np.tile(pop,(len(y),1))
  for method in list(maps)+['majority']:
   pred=np.argmax(out[method,task],axis=-1).astype('int16');stow[task+'_'+method]=pred
   correct=pred==y
   row=dict(language=l,task=task,method=method,classes=len(cls),observed=len(np.unique(y)),n=len(y),count=int(correct.sum()),score=float(correct.mean()),balanced=float(np.mean([correct[y==k].mean() for k in np.unique(y)])),native_dupe=int(dupe1.sum()),english_dupe=int(dupe2.sum()),fresh_n=int(fresh.sum()),fresh_score=float(correct[fresh].mean()))
   rows.append(row)
 return rows,stow
def process(l,r,root=None,routepath=None,checkroute=False):
 if root is None:root=Path('results/official')
 if routepath is None:routepath=Path('../results/routes')
 root.mkdir(exist_ok=True,parents=True)
 stem=l+'_'+str(r);us=[];vs=[];pids=[];sids=[];cids=[]
 diag=[]
 for i in range(3):
  x,y,u,v=trainpair(l,i,r)
  p=root/(stem+'_'+str(i)+'.npz')
  if p.exists():
   b=np.load(p)
   assert np.array_equal(b['source'],u) and np.array_equal(b['target'],v)
   z=b['pred'];w=b['seed']
  else:
   G,L=features(x);H,M=features(y)
   S=graph_seed(G,H,L,M);P=align(S,G,H)
   z=v[P.argmax(1)];w=v[assignment(S).argmax(1)]
   np.savez_compressed(p,source=u,target=v,pred=z,seed=w,confidence=P.max(1))
  us.extend(u);vs.extend(v);pids.extend(z);sids.extend(w)
  diag.append(float((u==z).sum()/np.isin(u,v).sum()))
  q=routepath/f'{l}_{i}_{r}.npz'
  if q.exists():
   c=np.load(q)
   assert set(c['source'].astype(int))==set(u) and set(c['target'].astype(int))==set(v)
   assert np.array_equal(c['pred_ids'].astype(int),c['target'].astype(int)[c['P'].argmax(1)])
   mapping={int(a):int(b) for a,b in zip(c['source'],c['pred_ids'])}
   cids.extend([mapping[j] for j in u])
 extra={'seed_opt':np.array(sids)}
 if len(cids)==len(us):extra['consensus']=np.array(cids)
 elif checkroute: raise FileNotFoundError(stem)
 rows,stow=classify(l,us,pids,vs,extra)
 for row in rows:
  row.update(overlap=r,train_exact=float(np.mean(diag)))
 np.savez_compressed(root/(stem+'.npz'),**stow)
 (root/(stem+'.json')).write_text(json.dumps(rows,indent=2))
 print(l,r,round(float(np.mean(diag)),3),[(r['classes'],r['method'],round(r['score'],3)) for r in rows if r['method'] in ('lexical','propagate','oracle','consensus')],flush=True)
if __name__=='__main__':
 for r in (1.,.8):
  for l in LANGS:
   if len(sys.argv)>1 and l not in sys.argv[1:]:continue
   process(l,r)
