"""ADMM re-solve of Djurić et al. AAAI 2012 Eq. 7 for a converged CKS comparator.

Splitting X=Y leaves the nonnegative constraint on Y and the quadratic objective
on X. In the two eigenspaces of G,H the smooth step has a diagonal operator and
a rank-2n update, solved by a cached 2n block Cholesky factor.
"""
from stabilized import *
from scipy.linalg import cho_factor,cho_solve
class Smooth:
 def __init__(self,A,B,rho=2.,c=10):
  self.rho=rho
  e,U=np.linalg.eigh(A);f,V=np.linalg.eigh(B)
  a=U.sum(0);b=V.sum(0);n=len(e)
  D=1/((e[:,None]-f[None,:])**2+rho)
  C=np.zeros((2*n,2*n))
  C[:n,n:]=D*a[:,None]*b
  C[n:,:n]=C[:n,n:].T
  np.fill_diagonal(C,np.r_[D@(b*b),D.T@(a*a)]+1/c)
  self.U=U;self.V=V;self.D=D
  self.a=a;self.b=b
  self.M=cho_factor(C,check_finite=False)
 def step(self,Z):
  U,V,a,b,D=self.U,self.V,self.a,self.b,self.D
  X=(U.T@Z@V)*(self.rho*D)
  y=np.r_[a-X@b,b-X.T@a]
  p,q=np.split(cho_solve(self.M,y,check_finite=False),2)
  X+=D*(p[:,None]*b+a[:,None]*q)
  return U@X@V.T
def solve_cks(G,H,mx=10000,rho=2.,alpha=1.6,silent=True):
 t0=time.process_time()
 A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 solver=Smooth(A,B,rho=rho)
 Y=np.ones_like(A)/len(A);U=np.zeros_like(A)
 fun=lambda q:cksfun(A,B,q)
 start=fun(Y)[0];prev=start;stable=0
 for k in range(1,mx+1):
  X=solver.step(Y-U)
  current=alpha*X+(1-alpha)*Y
  Z=np.maximum(current+U,0)
  U+=current-Z
  if k%20==0 or k==mx:
   val,g=fun(Z);res=np.linalg.norm(np.minimum(Z,g.reshape(Z.shape)))
   pri=np.linalg.norm(X-Z);dual=rho*np.linalg.norm(Z-Y)
   if not silent and (k<=100 or k%100==0 or k==mx):
    print(k,'cost/KKT/r/s/cpu',*(round(float(x),8) for x in (val,res,pri,dual,time.process_time()-t0)),flush=True)
   ok=(abs(val-prev)<1e-6 and res<5e-4 and pri<5e-5 and dual<5e-5)
   stable=stable+1 if ok else 0
   prev=val
   if stable==2:break
  Y=Z
 return Z,dict(steps=k,loss=float(val),initial=float(start),stopped=stable==2,rho=rho,alpha=alpha,kkt=float(res),primal=float(pri),dual=float(dual),margin=float(max(abs(Z.sum(1)-1).max(),abs(Z.sum(0)-1).max())),cpu=time.process_time()-t0)
def verify():
 rng=np.random.default_rng(551)
 A=norm(rng.normal(size=(11,13)));A=A@A.T
 B=norm(rng.normal(size=(11,10)));B=B@B.T
 rho=1.7;Z=rng.standard_normal(A.shape)
 Q=Smooth(A,B,rho).step(Z);der=cksfun(A,B,Q)[1].reshape(Q.shape)
 residual=np.max(abs(der+2*rho*(Q-Z)))
 assert residual<1e-8
 Y,stats=solve_cks(A,B)
 Y2,st2=cks(A,B,mx=900)
 assert stats['loss']<=st2['loss']+1e-6 and stats['stopped']
 print('verified',residual,stats['loss'],st2['loss'],flush=True)
def experiment(l):
 G,H,L,M,u,v,x,y=prep(False,l)
 root=Path('results/convex');root.mkdir(exist_ok=True,parents=True)
 rows=[];arrs={'source':u,'target':v}
 P,meta=solve_cks(G,H)
 for k,V in [('convex_raw',P),('convex',assignment(P))]:
  rows.append(dict(language=l,**meta,**evaluate(k,V,u,v,arrs)))
  print(k,l,round(rows[-1]['score'],4),meta,flush=True)
 np.savez_compressed(root/(l+'.npz'),**arrs)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 verify()
 if 'dev' in sys.argv:
  G,H,*_=prep(True,'ru')
  print(solve_cks(G,H,mx=1400,silent=False)[1],flush=True)
 if 'test' in sys.argv:
  for lang in LANGS:
   if not (Path('results/convex')/(lang+'.json')).exists():experiment(lang)
