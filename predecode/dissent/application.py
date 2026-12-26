from blind import *
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer
from fetch import tasks
tasks['intents']=('mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/{s}/{l}.json.gz',[])
def gram(x,y):
 tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),sublinear_tf=True,dtype=np.float32)
 u=tf.fit_transform(x);v=tf.transform(y)
 K=(u@u.T).toarray()
 return solve(K+.25*np.eye(len(K),dtype='float32'),(u@v.T).toarray(),assume_a='pos').T
def clean(s):return ' '.join(s.casefold().split())
def evaluate_app(l,r):
 sen=read('massive','en','test');snat=read('massive',l,'test')
 assert [z['id'] for z in sen]==[z['id'] for z in snat]
 key={int(z['id']):i for i,z in enumerate(sen)}
 sources=[];targets=[];maps={'propagate':[],'seed':[],'seed_opt':[],'shuffled':[]}
 for i in range(3):
  blob=np.load('results/blind/'+l+'_'+str(i)+'_'+str(r)+'.npz')
  u,v=blob['source'],blob['target']
  sources.extend([key[q] for q in u]);targets.extend([key[q] for q in v])
  for k in maps:
   idx=blob[k+'_left'] if k!='shuffled' else np.random.default_rng(i+232).permutation(len(v))
   maps[k].extend([key[q] for q in v[idx]])
 base=np.random.default_rng(8329).permutation(len(sen));test=base[1639:]
 assert len(set(test)&(set(sources)|set(targets)))==0
 assert set(sources)==set(base[:1536])
 known=[{clean(data[idx]['text']) for idx in base[:1639]} for data in [sen,snat]]
 test=[i for i in test if clean(sen[i]['text']) not in known[0] and clean(snat[i]['text']) not in known[1]]
 txt=[snat[j]['text'] for j in test]
 A=gram([snat[j]['text'] for j in sources],txt)
 E=gram([sen[j]['text'] for j in targets],txt)
 rows=[];stow={'test':np.array([int(sen[i]['id']) for i in test])}
 for task in ('massive','intents'):
  de=read(task,'en','test');dl=read(task,l,'test')
  # Validate task integrity before scoring.
  assert [(z['id'],z['text']) for z in de]==[(z['id'],z['text']) for z in sen]
  assert [(z['id'],z['text']) for z in dl]==[(z['id'],z['text']) for z in snat]
  assert [z['label'] for z in de]==[z['label'] for z in dl]
  cls,y=np.unique([z['label'] for z in de],return_inverse=True)
  W=np.eye(len(cls),dtype='float32')[y]
  logits={name:A@W[idx] for name,idx in maps.items()}
  logits.update(majority=np.tile(W[targets].mean(0),(len(test),1)),lexical=E@W[targets],oracle=A@W[sources])
  stow[task+'_truth']=y[test]; stow[task+'_classes']=cls
  for k,V in logits.items():
   pred=V.argmax(1); ok=pred==y[test]
   bal=np.mean([ok[y[test]==j].mean() for j in np.unique(y[test])])
   stow[task+'_'+k]=pred
   rows.append(dict(language=l,overlap=r,task=task,method=k,n=len(test),classes=len(cls),count=int(ok.sum()),score=float(ok.mean()),bal=float(bal)))
 root=Path('results/app');root.mkdir(exist_ok=True,parents=True)
 stem=root/(l+'_'+str(r))
 np.savez_compressed(str(stem)+'.npz',**stow)
 Path(str(stem)+'.json').write_text(json.dumps(rows,indent=2))
 print(l,r,[(row['classes'],row['method'],round(row['score'],3)) for row in rows if row['method'] in ('lexical','propagate','oracle')],flush=True)
if __name__=='__main__':
 for r in (1.,.8):
  for l in LANGS:evaluate_app(l,r)
