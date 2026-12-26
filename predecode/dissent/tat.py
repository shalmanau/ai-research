"""Domain transfer. One table of scores, one aligned per-item prediction archive per language."""
from blind import *
import hashlib
TLANGS='cmn rus jpn deu fra spa ita por tur ara heb hin kor ell vie tha ukr bel pes ind'.split()
def ensure(l):
 import requests
 p=Path('data')/('tat.'+l+'.gz')
 if not p.exists():
  r=requests.get('https://huggingface.co/datasets/mteb/tatoeba-bitext-mining/resolve/4f65d2990c55534b6aa84eeb7da78b1f13c97426/test/'+l+'-eng.jsonl.gz',timeout=50);r.raise_for_status()
  p.write_bytes(r.content)
 return hashlib.sha256(p.read_bytes()).hexdigest()
def tatrun(l,tab):
 sha=ensure(l)
 x,y,iy,u=pair(l,n=1000,test=True)
 v=u[iy];G,L=features(x);H,M=features(y)
 p=Path('results/tat');p.mkdir(exist_ok=True,parents=True)
 cols={'source':u,'target':v}
 rows=[]
 def add(k,P):
  res=evaluate(k,P,u,v,cols)
  rows.append(dict(language=l,sha=sha,**res))
  print(l,k,round(res['score'],4),flush=True)
 S=graph_seed(G,H,L,M)
 add('seed',sink(S))
 add('anonymous',align(S,G,H))
 X=Side(tab,x,'raw');Y=Side(tab,y,'raw')
 for k,R in base(X,Y):
  if k in ('raw','center','bm','tfidf','tfcenter','hmix'):add('static_'+k,R)
  if k=='tfcenter':add('static_tf_opt',assignment(R))
  if k=='hmix':
   add('static_hmix_opt',assignment(R))
   Q=sink(cal(R),1);GA=graph(X,'tf');HB=graph(Y,'tf')
   for j in range(3): Q=sink(cal(R)+cal(GA@Q@HB.T),1)
   add('static_3',Q)
 np.savez_compressed(p/(l+'.npz'),**cols)
 (p/(l+'.json')).write_text(json.dumps(rows,indent=2))
def hiddenrun(l):
 sha=ensure(l)
 root=Path('../data/tatoeba')
 data={}
 for model in ('labse','qe'):
  mp=root/('tatoeba_'+model+'.json')
  if not mp.exists():continue
  meta=json.loads(mp.read_text());assert meta['langs'][l]['sha']==sha
  rec=np.load(root/('tatoeba_'+model+'.npz'))
  data[model]=rec
 x,y,iy,u=pair(l,n=1000,test=True);v=u[iy]
 cached=Path('results/tat_hidden')/(l+'.npz')
 if cached.exists() and cached.with_suffix('.json').exists():
  with np.load(cached) as old:
   if 'qe_labse_bijection_left' in old and 'labse_qe_bijection_left' in old:
    assert np.array_equal(old['source'],u) and np.array_equal(old['target'],v)
    return
 out={};rows=[]
 for model,R in data.items():
  zz=R[l]; assert zz.shape==(5,len(u))
  meta=json.loads((root/('tatoeba_'+model+'.json')).read_text())
  assert (zz==np.arange(len(u))).mean(1).round(5).tolist()==meta['langs'][l]['score']
  for k,key in enumerate(('direct','direct_csls4','assignment')):
   if k==2:left=right=int((zz[-1]==np.arange(len(u))).sum())
   else:
    left=int((zz[2*k]==np.arange(len(u))).sum())
    right=int((zz[2*k+1]==np.arange(len(u))).sum())
   idx=model+'_'+key
   out[idx+'_left']=np.argsort(v)[zz[2*k,u]].astype('int32')
   pred=zz[2*k+1] if k<2 else np.argsort(zz[4])
   out[idx+'_right']=np.argsort(u)[pred[v]].astype('int32')
   assert left==sum(v[out[idx+'_left']]==u) and right==sum(u[out[idx+'_right']]==v)
   rows.append(dict(language=l,sha=sha,method=model+'_'+key,n=len(u),left=left,right=right,score=(left+right)/(2*len(u))))
 if len(data)==2:
  for a,b in [('labse','qe'),('qe','labse')]:
   G=data[a][l+'_left'][np.ix_(u,u)].astype('float32');H=data[b][l+'_right'][np.ix_(v,v)].astype('float32')
   W=latent(G,H,mode='squared')
   rows.append(dict(language=l,sha=sha,**evaluate(a+'_'+b,W,u,v,out)))
   rows.append(dict(language=l,sha=sha,**evaluate(a+'_'+b+'_bijection',assignment(W),u,v,out)))
 print(l,[(r['method'],round(r['score'],4)) for r in rows],flush=True)
 if rows:
  p=Path('results/tat_hidden');p.mkdir(exist_ok=True,parents=True)
  np.savez_compressed(p/(l+'.npz'),source=u,target=v,**out)
  (p/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 tab=Table('q2') if 'static' in sys.argv else None
 for l in TLANGS:
  if tab is not None:tatrun(l,tab)
  if 'hidden' in sys.argv:hiddenrun(l)
