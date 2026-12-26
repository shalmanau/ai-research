"""Numerically converged linear transport in the strongest prior warm GOAT baseline."""
from run_controls import *
from summarize import dump
from scipy.linalg import solve
import csv
REF=Path('results/goat_refine');REF.mkdir(exist_ok=True,parents=True)
def matrix(S,w):
 z=S+w[None,:];a=z.max(1);Q=np.exp(z-a[:,None]);s=Q.sum(1)
 return Q/s[:,None],float(np.sum(a+np.log(s)-w))
def precise(S,w=None,tol=1.e-6):
 P,err,w,calls=stabilized.balance(S,w)
 if err<=tol:return P,err,w,calls,0
 # The Hessian is a sum of categorical covariances. It is singular along
 # the potential-shift direction, so add positive diagonal damping.
 P,F=matrix(S,w)
 for i in range(60):
  g=P.sum(0)-1;err=float(max(abs(g)))
  if err<=tol:return P,err,w,calls,i
  H=-(P.T@P)
  H[np.diag_indices(len(S))]+=1+g+1.e-9
  d=solve(H,-g,assume_a='pos');d-=d.mean()
  assert np.dot(g,d)<0
  step=min(1.,20./max(abs(d)))
  for k in range(40):
   v=w+step*d
   Q,F1=matrix(S,v)
   if F1<=F+1.e-4*(g@d)*step+1.e-11:
    P,F,w=Q,F1,v;break
   step*=.5
  else:raise ArithmeticError('Newton line search stalled')
 return P,float(max(abs(P.sum(0)-1))),w,calls,60
def improved(A,B,start):
 n=len(A);x=start
 w=None;trace=[]
 for i in range(30):
  D=2*(A@x@B)
  Q,err,w,calls,nt=precise(D*(500/max(1.e-10,np.max(abs(D)))),w)
  b=goat.line(A,B,x,Q);Y=b*x+(1-b)*Q
  d=float(np.linalg.norm(Y-x)/np.sqrt(n))
  val=lambda P:np.sum((A@P@B)*P)
  assert val(Y)>=val(x)-1.e-7 and val(Y)>=val(Q)-1.e-7
  trace.append(dict(step=i+1,scaling_err=err,lbfgs=calls,newton=nt,factor=b,delta=d,score=val(Y)))
  x=Y
  if d<.03:break
 return x,trace
def check():
 goat.validate()
 R=np.random.default_rng(128).normal(size=(32,32))
 for scale in [8,80,500]:
  P,err,w,calls,nt=precise(R*scale/np.max(abs(R)))
  assert err<1.e-5 and (P>=0).all() and np.max(abs(P.sum(1)-1))<1.e-7
  if scale==8:assert np.max(abs(goat.lot(R,scale)[0]-P))<1.e-5
  print('Numerical check',scale,err,calls,nt,flush=True)
def case(l):
 name=REF/(l+'.json')
 if name.exists():return
 start=time.process_time()
 G,H,L,M,u,v=subgraph(l,False,512,0)
 S=graph_seed(G,H,L,M)
 warm,err,*_=stabilized.balance(S.astype('d'))
 assert err<1.e-4
 A,B=goat.similarity(G,'adj'),goat.similarity(H,'adj')
 # Re-run the capped original on the very same local input, including BLAS.
 capped,oldmeta=goat.goat(A,B,warm)
 P,trace=improved(A,B,warm)
 out=dict(source=u,target=v)
 before=evaluate('goat_capped',assignment(capped),u,v,out)
 row=dict(language=l,**evaluate('goat_refine',assignment(P),u,v,out))
 with np.load(Path('results/extra512_0')/(l+'.npz')) as z:
  assert np.array_equal(u,z['source']) and np.array_equal(v,z['target'])
  remote=z['goat_adj_warm_left'];old=out['goat_capped_left']
  assert before['left']==sum(v[old]==u)
  row.update(initial_error=err,original_kaggle=int(sum(v[remote]==u)),environment_changes=int(sum(remote!=old)),initial_correct=before['left'],initial_final_error=oldmeta['final_residual'],changed=int(sum(old!=out['goat_refine_left'])),max_scaling_error=max(x['scaling_err'] for x in trace),final_col_error=float(np.max(abs(P.sum(0)-1))),final_row_error=float(np.max(abs(P.sum(1)-1))),steps=len(trace),seconds=time.process_time()-start)
 print(l,row,flush=True)
 np.savez_compressed(name.with_suffix('.npz'),**out)
 name.write_text(json.dumps(dict(metrics=row,steps=trace),indent=2))
def aggregate():
 rows=[];trace=[]
 for l in LANGS:
  rec=REF/(l+'.json')
  if not rec.exists():continue
  block=json.loads(rec.read_text());row=block['metrics']
  with np.load(rec.with_suffix('.npz')) as z:
   assert np.array_equal(z['goat_refine_right'],np.argsort(z['goat_refine_left']))
   assert np.array_equal(z['goat_capped_right'],np.argsort(z['goat_capped_left']))
   assert row['initial_correct']==sum(z['source']==z['target'][z['goat_capped_left']])
   assert row['left']==row['right']==sum(z['source']==z['target'][z['goat_refine_left']])
  rows.append(row);trace.extend(dict(language=l,**r) for r in block['steps'])
 dump('goat_refine_rows',rows);dump('goat_refine_trace',trace)
 summary=dict(languages=len(rows),n=sum(x['n'] for x in rows),before=sum(x['initial_correct'] for x in rows),after=sum(x['left'] for x in rows),changed=sum(x['changed'] for x in rows),wins=sum(x['left']>x['initial_correct'] for x in rows),losses=sum(x['left']<x['initial_correct'] for x in rows),max_error=max(x['max_scaling_error'] for x in rows),final_error=max(x['final_col_error'] for x in rows))
 summary.update(kaggle=sum(x['original_kaggle'] for x in rows),environment_changes=sum(x['environment_changes'] for x in rows),before_final_error=max(x['initial_final_error'] for x in rows))
 print(summary,flush=True)
 dump('goat_refine_summary',[summary])
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  check()
  for l in LANGS:
   if not flags or l in flags:case(l)
 aggregate()
