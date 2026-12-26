"""Fairer multilingual comparison, same train IDs both sides and same head.
Uses the standalone Kaggle CPU encoder outputs, or the same files from a local run.
"""
from overlap import *
import hashlib
REMOTE=Path('../data/e5')
OUTM=Path('results/e5matched');OUTM.mkdir(exist_ok=True,parents=True)
SHA='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
class Archive:
 def __init__(self):
  self.meta=json.loads((REMOTE/'massive_e5.json').read_text())
  assert self.meta['weights']['model.safetensors']==SHA
  self.z=np.load(REMOTE/'massive_e5.npz')
  self.check=[]
 @functools.lru_cache(maxsize=7)
 def get(self,l,sp):
  key=l+'_'+sp
  split='train' if sp in ('dose','extra') else sp
  row=self.meta['info'][key]
  f=Path('data')/f'massive-{l}-{split}.json.gz'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha']
  z=self.z[key];ids=self.z[key+'_ids']
  assert z.shape==(row['n'],384) and len(ids)==len(set(ids))==len(z)
  assert np.max(abs(np.linalg.norm(z,axis=1)-1))<2e-6
  local=Path('data/e5')/(key+'.npz')
  if local.exists():
   with np.load(local) as a:
    assert np.array_equal(a['ids'],ids) and a['sha'].item()==SHA
    t=a['vec'];mk=float(np.min((t*z).sum(1)));err=float(np.max(abs(t-z)))
    assert mk>.9999 and err<1e-4
    self.check.append(dict(split=key,n=len(ids),max_error=err,min_cosine=mk))
    print('agreement',self.check[-1],flush=True)
  return ids,z
 def collect(self,splits):
  blocks=[self.get('en',sp) for sp in splits]
  ids=np.concatenate([v[0] for v in blocks]);vectors=np.concatenate([v[1] for v in blocks])
  assert len(ids)==len(set(ids))
  return {i:x for i,x in zip(ids,vectors)}
def Y(ids,classes,split='train'):
 out=[]
 for c,task in zip(classes,TASKS):
  pos={v:j for j,v in enumerate(c)}
  labels=entrain(task) if split=='train' else label_rows('en',task,split)
  out.append(np.array([pos[labels[i]] for i in ids]))
 return out
def onehot(ids,classes):
 return np.concatenate([np.eye(len(c),dtype='float32')[y] for c,y in zip(classes,Y(ids,classes))],axis=1)
def kernel(X,s):
 if s==1:return X
 return (.5+.5*X)**s
def model(T,V,weights,s,lam):
 if s==0:return weights[(V@T.T).argmax(1)]
 K=kernel(T@T.T,s)+lam*np.eye(len(T),dtype='float32')
 W=solve(K,weights,assume_a='pos')
 return kernel(V@T.T,s)@W
def validate(A,classes):
 ids,T=A.get('en','train');j,Q=A.get('en','validation')
 y=Y(j,classes,'validation');weights=onehot(ids,classes)
 scores={}
 for s,lam in [(k,w) for k in (1,4,16) for w in (.01,.1,.25,1.)]+[(0,1.)]:
  v=model(T,Q,weights,s,lam)
  key=str(s)+'_'+str(lam) if s else 'nn'
  scores[key]=[float((a.argmax(1)==b).mean()) for a,b in zip(np.split(v,[18],axis=1),y)]
 chosen=max(scores,key=lambda a:sum(scores[a]))
 report=dict(chosen=chosen,validation=scores)
 Path('results/e5matched_selection.json').write_text(json.dumps(report,indent=2))
 assert chosen=='16_0.1'
 f=Path('results/e5/selection.txt')
 if f.exists():assert chosen==json.loads(f.read_text())['chosen']
 print('verified English selection',chosen,scores[chosen],flush=True)
def score_rows(l,r,stow,tasks,items):
 rows=[]
 for t,(task,(truth,c)) in enumerate(zip(TASKS,tasks)):
  stow[task+'_truth']=truth
  for method,arr in items.items():
   pred=arr[t].astype('int16');ok=pred==truth
   f=stow['fresh']
   row=dict(language=l,task=task,overlap=r,method=method,n=len(ok),count=int(ok.sum()),score=float(ok.mean()),fresh_n=int(f.sum()),fresh_score=float(ok[f].mean()))
   if method+'_ids' in stow:
    pred_ids=stow[method+'_ids'];train=stow['training'];en=stow['english']
    m=np.isin(train,en).sum();a=(pred_ids==train).sum()
    row.update(match_shared=int(m),match_correct=int(a),match_score=float(a/m))
   rows.append(row);stow[task+'_'+method]=pred
 return rows
def split_scores(Q):
 return [z.argmax(1) for z in np.split(Q,[18],axis=1)]
def run_language(A,l,en,classes):
 u,X=A.get(l,'train');test,Q=A.get(l,'test')
 j,txt,tasks=officialrows(l)
 assert np.array_equal(test,j)
 assert all(np.array_equal(c,k[1]) for c,k in zip(classes,tasks))
 xlocal,_,_=prep_text(l);trainraw=[xlocal[i] for i in u]
 for r in (1.,.8):
  z=np.load('results/official/'+l+'_'+str(r)+'.npz')
  v=z['english'];assert np.array_equal(u,z['training']) and np.array_equal(z['test'],j)
  expected=np.concatenate([trainpair(l,i,r)[3] for i in range(3)])
  assert np.array_equal(v,expected)
  T=np.stack([en[i] for i in v])
  maps={k:[] for k in ['e5_nn','e5_csls','e5_assign']}
  disk=dict(training=u,english=v,test=test,fresh=~(z['dupe_en']|z['dupe_native']))
  for i in range(3):
   sl=slice(512*i,512*i+512);sim=X[sl]@T[sl].T
   for name,P in [('e5_nn',sim),('e5_csls',csls(sim,4)),('e5_assign',assignment(sim))]:
    maps[name].extend(v[sl][P.argmax(1)])
  for name,ids in maps.items():
   disk[name+'_ids']=np.array(ids)
   for i in range(3):
    sl=slice(512*i,512*i+512)
    assert np.isin(ids[sl],v[sl]).all()
    if name=='e5_assign':assert len(set(ids[sl]))==512
  # Fit independent regression columns together. Recover the old predictions
  # on the old mapping as a numerical control.
  combined=[onehot(z['propagate_ids'],classes)]+[onehot(maps[k],classes) for k in maps]
  tf,coef=fit(trainraw,np.concatenate(combined,axis=1))
  query=tf.transform(txt)@coef
  q0,*qs=np.split(query,len(combined),axis=1)
  changes=[int(np.sum(pred!=z[task+'_propagate'])) for task,pred in zip(TASKS,split_scores(q0))]
  assert max(changes)<=2
  items={name:split_scores(q) for name,q in zip(maps,qs)}
  weights=onehot(v,classes)
  items['direct_fixed']=split_scores(model(T,Q,weights,1,.25))
  items['direct_tuned']=split_scores(model(T,Q,weights,16,.1))
  rows=score_rows(l,r,disk,tasks,items)
  for rec in rows:rec['head_replay_disagreement']=changes[TASKS.index(rec['task'])]
  p=OUTM/(l+'_'+str(r))
  np.savez_compressed(str(p)+'.npz',**disk)
  Path(str(p)+'.json').write_text(json.dumps(rows,indent=2))
  print(l,r,changes,[(x['method'],x['task'],round(x['score'],4)) for x in rows],flush=True)
def dose(A,classes):
 en,Z=A.get('en','dose');rows=[]
 for i in range(3):
  sl=slice(i*512,(i+1)*512)
  ids,T=en[sl],Z[sl]
  assert np.array_equal(ids,inventory(FIRST[0],i,0)[3])
  weights=onehot(ids,classes)
  K=kernel(T@T.T,16)+.1*np.eye(len(T),dtype='float32')
  W=solve(K,weights,assume_a='pos')
  for l in TARGET:
   j,t=A.get(l,'test')
   test,_,tasks=officialrows(l);assert np.array_equal(j,test)
   choices=split_scores(kernel(t@T.T,16)@W)
   for k,(truth,cls),pred in zip(TASKS,tasks,choices):
    rows.append(dict(language=l,cohort=i,task=k,n=len(truth),score=float((pred==truth).mean()),count=int((pred==truth).sum())))
 dump('dose_e5',rows)
def audit(A):
 for sp in ['train','validation','extra','dose']:A.get('en',sp)
 for l in LANGS:A.get(l,'test')
 seen={r['split']:r for r in A.check}
 dump('e5_encoder_agreement',list(seen.values()))
def run():
 A=Archive()
 if 'audit' in sys.argv:audit(A);return
 classes=[x[1] for x in officialrows('de')[2]]
 validate(A,classes)
 en=A.collect(['train','extra'])
 for l in LANGS:run_language(A,l,en,classes)
 dose(A,classes);audit(A)
if __name__=='__main__':run()
