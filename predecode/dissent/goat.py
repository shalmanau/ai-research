"""Zero-anchor GOAT for symmetric graphs, Marchisio et al. EMNLP 2022.
Independent numerical implementation, using a matrix-vector Sinkhorn solve.
Compare https://github.com/neurodata/goat/blob/45a473a85c57a49e95b74e063c233b8d025b1332/pkg/pkg/gmp/qapot.py#L443-L509
"""
from stabilized import *
def similarity(G,kind):
 A=G.astype('float64')
 if kind=='adj':return A
 np.fill_diagonal(A,1)
 if kind=='centered':
  A=A-A.mean(0)-A.mean(1,keepdims=True)+A.mean()
  n=np.sqrt(np.clip(np.diag(A),1e-9,None));A=A/n[:,None]/n
 return .5*(A+A.T)
def lot(D,reg=500):
 # Uniform marginals of one per vertex. A single global exponential shift
 # avoids overflow and leaves the scaled transport unchanged.
 V=D*(reg/max(1e-10,np.max(np.abs(D))))
 K=np.exp((V-V.max()).clip(min=-650))
 u=np.ones(len(D))/len(D)
 for k in range(500):
  v=1./(K.T@u)
  u=1./(K@v)
  if k%10==0 and np.linalg.norm(v*(K.T@u)-1)<1e-9:break
 P=u[:,None]*K*v
 assert np.isfinite(P).all()
 return P,k+1,float(np.max(abs(P.sum(0)-1)))
def line(A,B,P,Q):
 # f(X)=<X,A X B>. For X=Q+t(P-Q), the variable part is a t² + b t.
 R=P-Q;AR=A@R
 a=float((AR*(R@B)).sum());b=float(2*(AR*(Q@B)).sum())
 if a<0:return float(np.clip(-b/(2*a),0,1))
 return float(a+b>0)
def goat(A,B,init=None):
 n=len(A);x=np.ones_like(A)/n if init is None else init
 errors=[];tot=0
 for k in range(30):
  P,t,err=lot(2*(A@x@B));errors.append(err);tot+=t
  b=line(A,B,x,P)
  Y=b*x+(1-b)*P
  delta=float(np.linalg.norm(Y-x)/np.sqrt(n));x=Y
  if delta<.03:break
 return x,dict(steps=k+1,total_scaling=tot,final_step=delta,max_residual=max(errors),final_residual=float(abs(x.sum(0)-1).max()))
def validate():
 rng=np.random.default_rng(35832)
 A=rng.normal(size=(8,8));A=A+A.T;B=rng.normal(size=(8,8));B=B+B.T
 for i in range(10):
  P=balance(rng.standard_normal(A.shape))[0]
  Q=balance(rng.standard_normal(A.shape))[0]
  b=line(A,B,P,Q)
  f=lambda x:((A@x@B)*x).sum()
  assert f(b*P+(1-b)*Q)>=max(f(t*P+(1-t)*Q) for t in np.linspace(0,1,1001))-1e-8
 D=rng.standard_normal((16,16));P,_,err=lot(D,reg=8)
 assert err<1e-7 and np.max(abs(P-balance(D*8/np.max(abs(D)))[0]))<1e-6
 print('symmetric line search and scaling checks passed',flush=True)
def run(l,root):
 G,H,L,M,u,v,*_=prep(False,l)
 warm,err,*_=balance(graph_seed(G,H,L,M).astype('float64'))
 assert err<1e-4
 rows=[];arrs=dict(source=u,target=v)
 for kind in ('raw','adj','centered'):
  A=similarity(G,kind);B=similarity(H,kind)
  for idx,init in enumerate((None,warm)):
   name='goat_'+kind+('_warm' if idx else '')
   P,meta=goat(A,B,init)
   row=dict(language=l,**meta,**evaluate(name,assignment(P),u,v,arrs))
   rows.append(row);print(row,flush=True)
 np.savez_compressed(root/(l+'.npz'),**arrs)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 validate()
 root=Path('results/goat');root.mkdir(exist_ok=True,parents=True)
 for l in LANGS:
  if not (root/(l+'.json')).exists():run(l,root)
