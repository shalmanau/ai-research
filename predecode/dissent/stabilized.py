"""Numerical audit of the entropic GW and convex kernelized sorting controls."""
from comparators import *
from scipy.optimize import minimize
def balance(S,b0=None):
 # Solve the smooth semi-dual over column potentials, with row potentials
 # eliminated exactly. Matrix scaling and this minimization have the same
 # optimality conditions. Keep a warm start through outer updates.
 A=S-S.max(1,keepdims=True)
 B=A.max(0);A=A-B[None,:]
 K=np.exp(A.clip(min=-650))
 def target(w):
  h=w-np.max(w)
  v=np.exp(h.clip(min=-650))
  z=K@v
  if z.min()<1e-290:
   from scipy.special import logsumexp
   logs=A+w[None,:];lz=logsumexp(logs,axis=1)
   return float((lz-w).sum()),np.exp(logs-lz[:,None]).sum(0)-1
  return float((np.log(z)-h).sum()),v*(K.T@(1/z))-1
 w=np.zeros(len(S)) if b0 is None else b0+B
 w=w-w.mean()
 res=minimize(target,w,jac=True,method='L-BFGS-B',options=dict(gtol=1e-7,ftol=1e-14,maxiter=300,maxcor=10))
 z=A+res.x[None,:];Q=np.exp(z-z.max(1,keepdims=True))
 Q/=Q.sum(1,keepdims=True)
 new=res.x-B
 return Q,float(np.max(abs(Q.sum(0)-1))),new-new.mean(),int(res.nit)
def exact(G,H,lam=2e-4,init=None,mx=40):
 n=len(G);A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 P=np.ones_like(A)/n if init is None else init.astype('float64')
 b=None;stats=[];end=None
 for i in range(mx):
  Q,err,b,steps=balance((2/(n*lam))*(A@P@B.T),b)
  assert np.isfinite(Q).all()
  delta=float(np.linalg.norm(P-Q)/np.linalg.norm(Q))
  stats.append([err,delta,steps]);P=Q
  if i+1==24:end=P.copy()
  if delta<1e-5 and err<1e-4:break
 return P,dict(lambda_fixed=lam,outer=i+1,max_outer_residual=max(x[0] for x in stats),final_residual=err,delta=delta,inner=sum(x[2] for x in stats)),(P if end is None else end)
def cksfun(A,B,V,c=10):
 P=V.reshape(A.shape)
 err=A@P-P@B
 r=P.sum(1)-1; q=P.sum(0)-1
 val=np.square(err).sum()+c*(r@r+q@q)
 grad=2*(A.T@err-err@B.T+c*(r[:,None]+q[None,:]))
 return val,grad.ravel()
def cks(G,H,mx=300):
 # Djuric et al. AAAI 2012 equation (7). Identical objective,
 # bound-constrained quasi-Newton solver in place of trust region.
 A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 x=np.ones(A.size,'float64')/len(A)
 fun=lambda u:cksfun(A,B,u)
 start=fun(x)[0]
 res=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(x),options=dict(gtol=1e-7,ftol=1e-7,maxiter=mx,maxcor=8))
 P=res.x.reshape(A.shape)
 return P,dict(steps=int(res.nit),loss=float(res.fun),initial=float(start),stopped=bool(res.success),status=res.message,margin=float(max(abs(P.sum(1)-1).max(),abs(P.sum(0)-1).max())))
def audit():
 z=np.random.default_rng(411)
 A=norm(z.standard_normal((10,7)));B=norm(z.standard_normal((10,8)))
 A=A@A.T;B=B@B.T;v=z.random(100)*.3;g=cksfun(A,B,v)[1]
 d=np.array([(cksfun(A,B,v+1e-5*u)[0]-cksfun(A,B,v-1e-5*u)[0])/2e-5 for u in np.eye(100)])
 assert np.max(abs(g-d))<2e-7
 C=z.standard_normal((16,16))*3
 P,e,_,_=balance(C)
 Q,_=transport(C,1024,1e-12)
 assert np.max(abs(P-Q))<1e-6
 print('gradient residual',np.max(abs(g-d)),'balancing agreement',np.max(abs(P-Q)),flush=True)
def experiment(l,mode):
 G,H,L,M,u,v,x,y=prep(False,l)
 root=Path('results/')/mode;root.mkdir(exist_ok=True,parents=True)
 rows=[];arrs={'source':u,'target':v}
 tic=time.perf_counter()
 def add(k,P,meta):
  rows.append(dict(language=l,**meta,**evaluate(k,P,u,v,arrs)))
  print(k,l,round(rows[-1]['score'],4),round(time.perf_counter()-tic,2),meta,flush=True)
 if mode=='stable':
  for seeded,lam in enumerate(selection()):
   P,meta,V=exact(G,H,lam,sink(graph_seed(G,H,L,M)) if seeded else None)
   name='gw_stable_warm' if seeded else 'gw_stable'
   add(name,P,meta);add(name+'_opt',assignment(P),meta);add(name+'_24',V,meta)
 else:
  P,meta=cks(G,H)
  add('cks_raw',P,meta);add('cks',assignment(P),meta)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
 np.savez_compressed(root/(l+'.npz'),**arrs)
if __name__=='__main__':
 audit()
 for lang in LANGS:
  for mode in ('stable','cks'):
   if mode in sys.argv and not (Path('results')/mode/(lang+'.json')).exists():experiment(lang,mode)
