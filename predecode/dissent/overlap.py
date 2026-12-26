"""New disjoint subsets for 0/20/50/80/100 percent English–target overlap."""
from official import *
from summarize import dump
from scipy.linalg import cho_factor,cho_solve
FIRST='pl tr ru zh-CN ar hi'.split();REST='ja ko he id'.split()
TARGET=FIRST+REST
HELP='de es fr nl pt it'.split()
OUT=Path('results/dose');OUT.mkdir(exist_ok=True,parents=True)
TASKS=('massive','intents')
COND=(0,102,256,410,512,-1)
def form(s):return ' '.join(re.sub(r'[^\w]+',' ',s.casefold()).split())
def inventory(l,i,k):
 ids,T=texts(l);en,E=texts('en')
 assert np.array_equal(ids,en)
 skip=np.random.default_rng(36571).permutation(len(ids))[:1845]
 base=np.random.default_rng(72711).permutation(np.setdiff1d(np.arange(len(ids)),skip))
 block=base[i*3000:(i+1)*3000]
 assert len(block)==3000
 v=block[:512];u=block[512:]
 seenT={form(T[j]) for j in v};seenE={form(E[j]) for j in v}
 if k==-1:
  u=np.array([j for j in u if form(T[j]) not in seenT and form(E[j]) not in seenE])
 m=max(0,k);u=np.r_[v[:m],u[:512-m]]
 dupT=sum(form(T[j]) in seenT for j in u[m:])
 dupE=sum(form(E[j]) in seenE for j in u[m:])
 if k==-1:assert dupT==dupE==0
 a=np.random.default_rng(94817+71*i).permutation(u)
 b=np.random.default_rng(65462+59*i).permutation(v)
 assert len(a)==len(b)==512 and len(set(a)&set(b))==m
 return [T[j] for j in a],[E[j] for j in b],ids[a],en[b],dict(shared=m,dup_hidden_target=dupT,dup_hidden_english=dupE)
def merged(H,M,v,i):
 # Related to ../anchors/route.py. Inputs are independently reordered.
 acc=4*H;lenacc=4*gaussian(M[:,None]).ravel()
 for j,l in enumerate(HELP):
  rows,T=texts(l);D={k:s for k,s in zip(rows,T)}
  ix=np.random.default_rng(11983+71*j+1337*i).permutation(v)
  G,L=features([D[k] for k in ix])
  P=blind(G,H,L,M)
  acc+=P.T@G@P;lenacc+=P.T@gaussian(L[:,None]).ravel()
 return acc/(4+len(HELP)),lenacc/(4+len(HELP))
def prepare(i):
 _,Y,_,v,_=inventory(FIRST[0],i,0)
 H,M=features(Y)
 f=OUT/('refs_'+str(i)+'.npz')
 if f.exists():
  with np.load(f) as z:
   assert np.array_equal(z['target'],v)
   mergedH=z['graph'];mergedM=z['lengths']
 else:
  mergedH,mergedM=merged(H,M,v,i)
  np.savez_compressed(f,target=v,graph=mergedH,lengths=mergedM)
 return v,H,M,mergedH,mergedM
def mappings(X,u,v,ref,i,disk):
 w,H,M,J,N=ref;assert np.array_equal(v,w)
 G,L=features(X)
 S=graph_seed(G,H,L,M)
 out={}
 for name in ('graphonly','propagate','consensus','seed_opt'):
  if name=='graphonly':P=blind(G,H)
  elif name=='propagate':P=align(S,G,H)
  elif name=='consensus':P=blind(G,J,L,N)
  else:P=assignment(S)
  out[name]=v[P.argmax(1)][None,:]
  disk[name+'_ids']=out[name][0];disk[name+'_confidence']=P.max(1)
 out['random']=np.stack([np.random.default_rng(332921+1009*i+j).permutation(v) for j in range(16)])
 disk['random_ids']=out['random']
 out['oracle']=u[None,:]
 return out
def krr(X,queries):
 from sklearn.feature_extraction.text import TfidfVectorizer
 tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,dtype=np.float32)
 C=tf.fit_transform(X);Q=tf.transform(queries)
 K=(C@C.T).toarray()
 U=cho_factor(K+np.eye(len(X),dtype='float32')*.25)
 return cho_solve(U,(C@Q.T).toarray()).T
@functools.lru_cache(maxsize=24)
def officialrows(l):
 tr,ids,T=prep_text(l)
 if l=='en':return ids,T,None
 z=np.load('results/official/'+l+'_1.0.npz')
 assert np.array_equal(z['test'],ids)
 return ids,T,[(z[k+'_truth'],z[k+'_classes']) for k in TASKS]
@functools.lru_cache(maxsize=2)
def entrain(task):return label_rows('en',task,'train')
def summarize_cell(l,i,k,u,v,X,Y,maps,info,disk):
 j,test,targets=officialrows(l);ej,eng,_=officialrows('en')
 assert np.array_equal(j,ej) and not set(j)&(set(u)|set(v))
 disk['test']=j
 known={clean(s) for s in X};seen={clean(s) for s in Y}
 fresh=np.array([clean(x) not in known and clean(y) not in seen for x,y in zip(test,eng)])
 disk['fresh']=fresh
 C=krr(X,test);E=krr(Y,test)
 rows=[]
 for task,(y,classes) in zip(TASKS,targets):
  disk[task+'_truth']=y
  labels=entrain(task);ids={c:m for m,c in enumerate(classes)};eye=np.eye(len(ids),dtype='float32')
  def lab(a):
   return np.array([ids[labels[t]] for t in a.ravel()]).reshape(a.shape)
  true=lab(u);en=lab(v);c=len(ids)
  freq=np.bincount(en,minlength=c)
  most=freq.argmax()
  expected=float((freq[true]/len(v)).mean())
  weights=1/np.bincount(y,minlength=c)[y]
  for name in list(maps)+['lexical','majority']:
   metrics={}
   if name=='majority':pred=np.full((1,len(y)),most)
   elif name=='lexical':pred=(E@eye[en]).argmax(1)[None,:]
   else:
    pairs=maps[name];dest=lab(pairs)
    # Independent one-hot columns, one model per inferred mapping.
    A=eye[dest].transpose(1,0,2).reshape(len(u),-1)
    pred=(C@A).reshape(len(y),len(pairs),c).argmax(2).T
    agreement=(dest==true).mean(1)
    metrics.update(agreement=float(agreement.mean()),agreement_sd=float(agreement.std()))
    if name!='oracle':
     correct=(pairs==u).sum(1)
     metrics.update(rank1=float(correct.mean()/info['shared']) if info['shared'] else None,distinct_en=float(np.mean([len(set(row)) for row in pairs])))
   ok=pred==y
   disk[task+'_'+name]=pred.astype('int16')
   rows.append(dict(language=l,cohort=i,condition='strict' if k<0 else str(k),task=task,method=name,**info,**metrics,random_agreement_expectation=expected,train=len(v),n=len(y),repeats=len(pred),score=float(ok.mean()),correct=float(ok.sum(1).mean()),seed_sd=float(ok.mean(1).std()),balanced=float((ok@weights).mean()/weights.sum()),fresh_n=int(fresh.sum()),fresh_score=float(ok[:,fresh].mean())))
 return rows
def run(l,i,k,ref):
 start=time.process_time()
 X,Y,u,v,info=inventory(l,i,k)
 disk=dict(training=u,english=v)
 maps=mappings(X,u,v,ref,i,disk)
 rows=summarize_cell(l,i,k,u,v,X,Y,maps,info,disk)
 p=OUT/f'{l}_{i}_{k}'
 np.savez_compressed(str(p)+'.npz',**disk)
 Path(str(p)+'.json').write_text(json.dumps(rows,indent=2))
 print(l,i,k,'cpu',round(time.process_time()-start,2),{name:[round(z['score'],4) for z in rows if z['method']==name] for name in ('random','majority','graphonly','propagate','consensus','oracle')},flush=True)
def aggregate():
 rows=[]
 for p in sorted(OUT.glob('*.json')):rows.extend(json.loads(p.read_text()))
 dump('dose_rows',rows);result=[]
 for tag,ls,ids in [('pilot',FIRST,[0]),('extra',REST,[0]),('replicate',TARGET,[1,2]),('all',TARGET,[0,1,2])]:
  entries=[z for z in rows if z['language'] in ls and z['cohort'] in ids]
  for k in COND:
   condition='strict' if k<0 else str(k)
   for task in TASKS:
    A=[z for z in entries if z['condition']==condition and z['task']==task]
    line={}
    for m in sorted(set(z['method'] for z in A)):
     g=[z for z in A if z['method']==m]
     if len(g)!=len(ls)*len(ids):continue
     row=dict(group=tag,task=task,condition=condition,method=m,n_languages=len(ls),cohorts=len(ids),shared_per_language=max(k,0),n_test_per_language=2974)
     for key in ('score','balanced','fresh_score','fresh_n','seed_sd','agreement','random_agreement_expectation','rank1','distinct_en','dup_hidden_english','dup_hidden_target'):
      if g[0].get(key) is not None:row[key]=float(np.mean([z[key] for z in g]))
     row.update(worst=min(z['score'] for z in g),best=max(z['score'] for z in g))
     result.append(row);line[m]=round(row['score']*100,2)
    if line:print(tag,task,condition,line,flush=True)
 dump('dose_summary',result)
if __name__=='__main__':
 flags=sys.argv[1:] or ['pilot']
 if 'pilot' in flags or 'full' in flags:
  for i in ([0,1,2] if 'full' in flags else [0]):
   ref=prepare(i)
   for k in COND:
    for l in (TARGET if 'full' in flags else FIRST):
     if not (OUT/f'{l}_{i}_{k}.json').exists():run(l,i,k,ref)
 aggregate()
