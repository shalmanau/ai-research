"""Unrestricted E5 baselines for identical closed bitext retrieval inputs."""
from blind import *
from summarize import dump
from scipy.stats import rankdata
CACHE=Path('data/e5_english_test.npz')
def encode_query_text():
 import kaggle_e5
 kaggle_e5.t.set_num_threads(1);kaggle_e5.t.set_num_interop_threads(1)
 data=read('massive','en','test')
 ids=np.asarray([int(r['id']) for r in data])
 model=kaggle_e5.E5(Path('../cache/multilingual-e5-small'))
 T,tokens=model.encode([r['text'] for r in data])
 print('English test',T.shape,tokens,flush=True)
 np.savez(CACHE,ids=ids,vec=T,sha=kaggle_e5.HASH['model.safetensors'])
def auc(y,s):
 p=y.sum();n=len(y)-p
 if n*p==0:return None
 return float((rankdata(s)[y].sum()-p*(p+1)/2)/(n*p))
def compare():
 root=Path('results/closed_e5');root.mkdir(exist_ok=True,parents=True)
 z=np.load(CACHE)
 D=np.load('../data/e5/massive_e5.npz')
 meta=json.loads(Path('../data/e5/massive_e5.json').read_text())
 assert z['sha'].item()==meta['weights']['model.safetensors']
 T=z['vec'];ids=z['ids'];pos={k:i for i,k in enumerate(ids)}
 assert len(T)==len(pos)==2974
 rows=[]
 for l in LANGS:
  X=D[l+'_test'];assert np.array_equal(D[l+'_test_ids'],ids)
  for r in (1.,.8):
   for j in range(3):
    key=l+'_'+str(j)+'_'+str(r)
    old=np.load('results/blind/'+key+'.npz')
    u=old['source'];v=old['target']
    C=X[[pos[i] for i in u]]@T[[pos[i] for i in v]].T
    disk=dict(source=u,target=v);local=[]
    for name,P in [('e5_cosine',C),('e5_csls4',csls(C,4)),('e5_hungarian',assignment(C))]:
     out=evaluate(name,P,u,v,disk)
     rec=dict(language=l,cohort=j,overlap=r,**out)
     if name!='e5_hungarian':
      rec['left_presence_auc']=auc(np.isin(u,v),P.max(1))
      rec['right_presence_auc']=auc(np.isin(v,u),P.max(0))
     local.append(rec);rows.append(rec)
    np.savez_compressed(root/(key+'.npz'),**disk)
    (root/(key+'.json')).write_text(json.dumps(local,indent=2))
  print(l,flush=True)
 summary=[]
 for r in (1.,.8):
  for m in ['e5_cosine','e5_csls4','e5_hungarian']:
   A=[z for z in rows if z['method']==m and z['overlap']==r]
   row=dict(method=m,overlap=r,score=float(np.mean([z['score'] for z in A])),correct=sum(z['left']+z['right'] for z in A),n=2*sum(z['n'] for z in A))
   if m!='e5_hungarian' and r<1:row['presence_auc']=float(np.mean([z[key] for z in A for key in ('left_presence_auc','right_presence_auc')]))
   summary.append(row);print(row,flush=True)
 dump('closed_e5',rows);dump('closed_e5_summary',summary)
if __name__=='__main__':
 if not CACHE.exists():encode_query_text()
 compare()
