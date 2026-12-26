"""Blind matching and held-out evaluation. All matcher inputs are aggregate graphs and lengths."""
from hidden import *
import csv,hashlib
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
def features(x):
 k='x' if np.median([s.strip().count(' ') for s in x])==0 else 'm+r'
 return textgraph(x,k)
def graph_seed(G,H,Lx,Ly):
 return seeds(G,H,Lx,Ly)[2]
def align(S,G,H,nit=24,trace=None):
 return calc(S,G,H,nit=nit,pre=True,power=.75,prior=.5,temp=4,trace=trace)
def blind(G,H,Lx=None,Ly=None):
 if Lx is None:Lx=np.ones(len(G))
 if Ly is None:Ly=np.ones(len(H))
 return align(graph_seed(G,H,Lx,Ly),G,H)
def datasets(l,ix,overlap=1.,n=512):
 xx=read('massive',l,'test');yy=read('massive','en','test')
 assert [z['id'] for z in xx]==[z['id'] for z in yy]
 ids=np.array([z['id'] for z in yy],int)
 assert len(np.unique(ids))==len(ids)
 base=np.random.default_rng(8329).permutation(len(yy))
 n_common=int(round(n*overlap));s=base[ix*n:(ix+1)*n]
 assert len(s)==n
 u=s.copy();v=np.r_[s[:n_common],base[3*n:3*n+n-n_common]]
 i=np.random.default_rng(1712+ix).permutation(u)
 j=np.random.default_rng(5996+ix).permutation(v)
 return [xx[k]['text'] for k in i],[yy[k]['text'] for k in j],ids[i],ids[j]
def assignment(S):
 i,j=linear_sum_assignment(-S)
 out=np.zeros_like(S,dtype='float32');out[i,j]=1
 return out
def structural(G,H,Lx,Ly):
 S=graph_seed(G,H,Lx,Ly)
 # standardized graph profile similarity before iteration
 yield 'seed',sink(S)
 yield 'seed_opt',assignment(S)
 yield 'propagate',align(S,G,H)
def diagnostic(G,H,Lx,Ly):
 # Monotone length only, 2-Wasserstein structural distances and lengthless system
 X=np.sort(G,axis=1);Y=np.sort(H,axis=1)
 yield 'sorted_opt',assignment(X@Y.T)
 yield 'length_opt',assignment(-(rankdata(Lx)[:,None]-rankdata(Ly)[None,:])**2)
 yield 'graphonly',blind(G,H)
 # normalized Sinkhorn relaxed quadratic assignment, no reinforcement term, uniform initialization
 P=sink(np.zeros_like(G));A=norm(G);B=norm(H)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 yield 'qap',P
 # same raw graphs as above, initialized by the actual structural features
 S=graph_seed(G,H,Lx,Ly)
 P=sink(S)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 yield 'qap_seed',P
def evaluate(name,S,X,Y,stow):
 assert np.isfinite(S).all()
 p=S.argmax(1);q=S.argmax(0);sx=np.isin(X,Y);sy=np.isin(Y,X)
 assert sx.sum()==sy.sum()
 s=S[np.arange(len(X)),p];t=S[q,np.arange(len(Y))]
 stow[name+'_left']=p.astype('int32');stow[name+'_right']=q.astype('int32');stow[name+'_conf1']=s;stow[name+'_conf2']=t
 left=int((X==Y[p]).sum());right=int((Y==X[q]).sum())
 n=int(sx.sum())
 return dict(method=name,n=n,left=left,right=right,score=(left+right)/(2*n))
def compute(l,i,r,diagnose=False):
 x,y,u,v=datasets(l,i,r)
 G,L=features(x);H,M=features(y);stow=dict(source=u,target=v)
 rows=[]
 runs=[structural(G,H,L,M)]
 if diagnose:runs+=[diagnostic(G,H,L,M)]
 for methods in runs:
  for name,S in methods:
   row=evaluate(name,S,u,v,stow)
   rows.append(dict(language=l,cohort=i,overlap=r,**row))
 root=Path('results/blind');root.mkdir(exist_ok=True,parents=True)
 stem=root/(l+'_'+str(i)+'_'+str(r))
 np.savez_compressed(str(stem)+'.npz',**stow)
 Path(str(stem)+'.json').write_text(json.dumps(rows,indent=2))
 print(l,i,r,' '.join(a['method']+'='+str(round(a['score'],3)) for a in rows),flush=True)
 return rows
if __name__=='__main__':
 for i in range(3):
  for r in (1.,.8):
   for l in LANGS:
    compute(l,i,r,i==0 and r==1.)
