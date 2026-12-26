from geom import *
from scipy.optimize import quadratic_assignment
def transform(K,mode):
 if mode=='raw':
  G=K.copy(); np.fill_diagonal(G,0)
 elif mode=='center':
  G=center(K)
 elif mode=='relu': G=center(K).clip(min=0)
 elif mode=='std':
  Q=K-K.mean(1,keepdims=True)-K.mean(0)+K.mean()
  n=np.sqrt(Q.diagonal().clip(min=1e-5));G=Q/n[:,None]/n
  np.fill_diagonal(G,0)
 elif mode=='stdpos':G=transform(K,'std').clip(min=0)
 elif mode=='squared':G=transform(K,'std').clip(min=0)**2
 elif mode.startswith('top'):
  v=int(mode[3:]);G=transform(K,'std')
  G=np.maximum(G-np.partition(G,-v,axis=1)[:,[-v]],0)
 else:raise KeyError(mode)
 return G
def latent(G,H,mode='stdpos',nit=24,p=.75,prior=.5,t=4,trace=None):
 g=transform(G,mode);h=transform(H,mode)
 la=np.ones(len(g),'float32');lb=np.ones(len(h),'float32')
 S=seeds(g,h,la,lb)[2]
 return calc(S,g,h,nit=nit,power=p,prior=prior,temp=t,trace=trace)
def local_dev():
 root=Path('../../frontier/data')
 rows=json.loads((root/'language2/items.json').read_text())
 ix=np.array([i for i,(sp,l,*a) in enumerate(rows) if sp=='train' and l=='en' and len(a)>1])
 # development only on English train, separately embedded by two Qwen3 checkpoints, no shared model dimensions
 ix=np.random.default_rng(591).choice(ix,384,replace=False)
 yi=np.random.default_rng(888).permutation(len(ix))
 K=norm(np.load(root/'language2/emb4-1.npy')[ix].astype('float32'))
 G=K@K.T
 for sub in ('language2/emb06-1.npy','language1/ouro26-1.npy','language1/ouro26-4.npy'):
  V=norm(np.load(root/sub)[ix[yi]].astype('float32'));H=V@V.T
  print(sub,flush=True)
  for mode in ('raw','center','relu','std','stdpos','squared','top25'):
   tr=[]
   R=latent(G,H,mode,trace=tr)
   print(mode,[graph_stats(tr[j-1],yi) for j in (1,3,6,12,24)],flush=True)
if __name__=='__main__':local_dev()
