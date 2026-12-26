"""Direct classifier of structural profile roles as an explanation of zero-overlap results."""
from overlap import *
from sklearn.ensemble import ExtraTreesClassifier
ROL=Path('results/role');ROL.mkdir(exist_ok=True,parents=True)
def signature(text):
 G,L=features(text)
 feats={}
 for key,W in (('graph',np.ones_like(L)),('shape',L)):
  Z=descriptor(G,W)
  feats[key]=np.concatenate([Z,local(G,Z)],axis=1)
 feats['length']=((rankdata(L)-.5)/len(L)).astype('float32')
 return feats
def kernel(X,Y):
 return np.exp(2*(norm(X)@norm(Y).T-1))
def forest():
 return ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,max_features='sqrt',bootstrap=False,n_jobs=1,random_state=20366)
def fit_all(i):
 _,Y,_,v,_=inventory(FIRST[0],i,0)
 src=signature(Y)
 tasks=officialrows(FIRST[0])[2]
 models={}
 for method in ('graph','shape'):
  U=src[method];K=kernel(U,U);K+=.25*np.eye(len(U),dtype='float32')
  for task,(_,cls) in zip(TASKS,tasks):
   lookup={c:j for j,c in enumerate(cls)};d=entrain(task)
   y=np.array([lookup[d[j]] for j in v])
   target=np.eye(len(cls),dtype='float32')[y]
   rf=forest().fit(U,y)
   w=solve(K,target,assume_a='pos')
   models[method,task]=(U,rf,w,target)
 return v,src,models
def project(src,features,models,task):
 delta=(features['length'][:,None]-src['length'][None,:])/.05
 W=np.exp(-.5*delta**2);W/=W.sum(1,keepdims=True)
 yield 'length',W@models['graph',task][-1]
 for method in ('graph','shape'):
  target=features[method]
  U,rf,w,hot=models[method,task]
  p=rf.predict_proba(target).astype('float32')
  z=np.zeros_like(hot);z[:,rf.classes_]=p
  yield method+'_trees',z
  yield method+'_trees_hard',np.eye(z.shape[1],dtype='float32')[z.argmax(1)]
  yield method+'_rbf',kernel(target,U)@w
def run(l,i,k,bank):
 X,Y,u,v,info=inventory(l,i,k);en,src,models=bank
 assert np.array_equal(v,en)
 z=np.load(OUT/f'{l}_{i}_{k}.npz')
 assert np.array_equal(z['training'],u) and np.array_equal(z['english'],v)
 test,T,tasks=officialrows(l);assert np.array_equal(test,z['test'])
 F=signature(X);C=krr(X,T)
 disk=dict(test=test,training=u,english=v)
 rows=[]
 for task,(y,classes) in zip(TASKS,tasks):
  lookup={c:j for j,c in enumerate(classes)};d=entrain(task)
  train=np.array([lookup[d[j]] for j in u])
  yweights=1./np.bincount(y)[y]
  for m,A in project(src,F,models,task):
   q=A.argmax(1);pred=(C@A).argmax(1)
   ok=(pred==y);fresh=z['fresh']
   rows.append(dict(language=l,cohort=i,condition='strict' if k<0 else str(k),task=task,method=m,score=float(ok.mean()),balanced=float((ok@yweights)/yweights.sum()),fresh_score=float(ok[fresh].mean()),agreement=float((q==train).mean())))
   disk[task+'_'+m]=pred.astype('int16');disk[task+'_'+m+'_training']=q.astype('int16')
 p=ROL/f'{l}_{i}_{k}'
 np.savez_compressed(str(p)+'.npz',**disk)
 Path(str(p)+'.json').write_text(json.dumps(rows,indent=2))
 print(l,i,k,[(z['method'],round(z['score'],3)) for z in rows if z['task']=='massive'],flush=True)
def summarize_roles():
 rows=[]
 for root in (OUT,ROL):
  for p in sorted(root.glob('*.json')):
   rows.extend([z for z in json.loads(p.read_text()) if z['condition'] in ('0','strict','512')])
 dump('role_details',rows);table=[]
 for tag,ls,ids in [('pilot',FIRST,[0]),('extra',REST,[0]),('replicate',TARGET,[1,2]),('all',TARGET,[0,1,2])]:
  entries=[z for z in rows if z['language'] in ls and z['cohort'] in ids]
  for key in ('0','strict','512'):
   for task in TASKS:
    A=[z for z in entries if z['condition']==key and z['task']==task]
    line={}
    for m in sorted(set(z['method'] for z in A)):
     g=[z for z in A if z['method']==m]
     if len(g)!=len(ls)*len(ids):continue
     row=dict(group=tag,task=task,condition=key,method=m,n_languages=len(ls),cohorts=len(ids),n_test_per_language=2974)
     for field in ('score','balanced','fresh_score','agreement'):
      if g[0].get(field) is not None:row[field]=float(np.mean([z[field] for z in g]))
     table.append(row);line[m]=round(row['score']*100,2)
    if line:print(tag,task,key,line,flush=True)
 dump('role_summary',table)
if __name__=='__main__':
 for i in range(3):
  bank=fit_all(i)
  for k in (0,-1,512):
   for l in TARGET:
    if (OUT/f'{l}_{i}_{k}.npz').exists() and not (ROL/f'{l}_{i}_{k}.json').exists():run(l,i,k,bank)
 summarize_roles()
