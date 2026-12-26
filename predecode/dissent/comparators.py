"""Entropic GW (Alvarez-Melis & Jaakkola, 2018, Algorithm 1) and FAQ.
No coordinate alignment or seed pairs. Same graph preprocessing, no graph whitening.
"""
from blind import *
def transport(C,loops=128,eps=1e-4):
 # Marginals are 1 for P=n*Gamma. Row/column shifts do not change the
 # converged matrix. Use float64 to keep sharp but finite kernels.
 C=C-C.max(axis=1,keepdims=True)
 C=C-C.max(axis=0,keepdims=True)
 K=np.exp(C.clip(min=-650))
 b=np.ones(len(C),dtype='float64')
 for i in range(loops):
  a=1./(K@b); b=1./(K.T@a)
  if i%8==7:
   err=float(np.max(np.abs(a*(K@b)-1)))
   if err<eps:break
 P=a[:,None]*K*b[None,:]
 assert np.isfinite(P).all()
 return P,err
def gw(G,H,lam=5e-5,init=None,nit=24,tol=1e-5,stats=None):
 # In the paper the cost equals f_i + g_j - 2*Cs @ Gamma @ Ct.T.
 # The terms f_i+g_j are eliminated by Sinkhorn's marginal constraints.
 # Our representation P=n Gamma, with n items on either side.
 n=len(G);A=G.astype(np.float64);B=H.astype(np.float64)
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 P=np.ones_like(A)/n if init is None else init.astype('float64')
 for i in range(nit):
  Q,err=transport((2/(n*lam))*(A@P@B.T))
  delta=np.linalg.norm(P-Q)/np.linalg.norm(Q)
  P=Q
  if delta<tol:break
 if stats is not None:stats.update(outer=i+1,rowerr=err,delta=float(delta))
 return P
def vmap(C):
 # Artetxe et al. ACL 2018, seed dictionary from sorted spectral
 # profiles, after length normalization and global centering.
 K=C.copy().astype('float64');np.fill_diagonal(K,1.)
 K=K-K.mean(0)-K.mean(1,keepdims=True)+K.mean()
 s=np.sqrt(np.clip(np.diag(K),1e-8,None)); K=K/s[:,None]/s
 e,U=np.linalg.eigh(K)
 R=(U*np.sqrt(e.clip(min=0)))@U.T
 return pcos(norm(np.sort(R,axis=1)))
def faq(G,H):
 A=G.astype('float64');B=H.astype('float64')
 # Blank diagonals avoid self-reinforcing FAQ. Constant diagonal is
 # irrelevant for permutations, but changes the continuous relaxation.
 r=quadratic_assignment(A,B,method='faq',options=dict(maximize=True,P0='barycenter',maxiter=30,tol=.03,shuffle_input=False,rng=514))
 return np.eye(len(G),dtype='float32')[r.col_ind]
def prep(dev,l):
 if dev:
  x,y,j,s=pair(l,n=512)
  u=s;v=s[j]
 else:x,y,u,v=datasets(l,0,1.0)
 G,L=features(x);H,M=features(y)
 return G,H,L,M,u,v,x,y
def select():
 rows=[];stats=[]
 for l in ['de','es','ru','ar','zh-CN','ja']:
  G,H,L,M,u,v,_,_=prep(True,l)
  q=sink(graph_seed(G,H,L,M))
  for seeded in (0,1):
   for lam in (1e-5,5e-5,1e-4,2e-4,5e-4):
    meta=dict(language=l,seeded=seeded,lam=lam)
    P=gw(G,H,lam,q if seeded else None,stats=meta)
    scores=evaluate('gw',P,u,v,{})
    scores2=evaluate('hungarian',assignment(P),u,v,{})
    meta.update(score=scores['score'],score_opt=scores2['score'])
    rows.append(meta); print(meta,flush=True)
 with open('results/gw_dev.json','w') as f:json.dump(rows,f,indent=2)
def selection():
 rows=json.loads(Path('results/gw_dev.json').read_text())
 def pick(seeded):
  sub=[r for r in rows if r['seeded']==seeded]
  return max(sorted(set(r['lam'] for r in sub)),key=lambda l:np.mean([r['score'] for r in sub if r['lam']==l]))
 return pick(0),pick(1)
def run_tests():
 best,best2=selection()
 print('selected',best,best2,flush=True)
 root=Path('results/gw');root.mkdir(exist_ok=True,parents=True)
 for l in LANGS:
  G,H,L,M,u,v,x,y=prep(False,l)
  a=b=None
  arrays=dict(source=u,target=v); rows=[]
  for name,lam,init in [('gw',best,None),('gw_warm',best2,sink(graph_seed(G,H,L,M)))]:
   meta={'lam':lam}
   P=gw(G,H,lam,init,stats=meta)
   for nm,V in [(name,P),(name+'_opt',assignment(P))]:
    rows.append(dict(language=l,**meta,**evaluate(nm,V,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('faq',faq(G,H),u,v,arrays)))
  vec=csls(vmap(G)@vmap(H).T,10)
  rows.append(dict(language=l,**evaluate('vecmap_init',vec,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('vecmap_init_opt',assignment(vec),u,v,arrays)))
  # Cross-character comparator, intentionally relaxed information.
  from sklearn.feature_extraction.text import CountVectorizer
  C=CountVectorizer(analyzer='char_wb',ngram_range=(2,4),dtype=np.float32)
  T=C.fit_transform(x+y)
  class Ay:
   def __init__(self,Z):
    self.T=Z;self.L=np.asarray(Z.sum(1)).reshape(-1);self.ids=np.arange(Z.shape[1])
    df=np.diff(Z.tocsc().indptr)
    self.idf=np.log((len(x)+1)/(df+1))
  raw=lexical(Ay(T[:len(x)]),Ay(T[len(x):]))
  rows.append(dict(language=l,**evaluate('bm25',raw,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('bm25_opt',assignment(raw),u,v,arrays)))
  print(l,[(r['method'],round(r['score'],4)) for r in rows],flush=True)
  np.savez_compressed(root/(l+'.npz'),**arrays)
  (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 if 'dev' in sys.argv:select()
 if 'test' in sys.argv:run_tests()
