"""Lossy signed residual code with the existing lexical postings as common data."""
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from reserve_score import rows,progress
from zero import normalize
from zero_run import old_docs
from bridge import Z
from compression import factors,scalar,orient,Code
from scipy.sparse.linalg import eigsh
from experiment import emit_csv
import struct
import numpy as np
import hashlib,time,sys,gc
K=64
def sq(x):return np.einsum('ij,ij->',x,x)
def residual_blob(alpha,signs,f):
 assert f.shape[1]==64 and len(signs)==64
 return struct.pack('<d',alpha)+np.packbits(signs<0,bitorder='little').tobytes()+scalar(f,2).payload
def read_blob(blob,n):
 assert len(blob)==16*n+144
 alpha=struct.unpack('<d',blob[:8])[0]
 signs=1.-2.*np.unpackbits(np.frombuffer(blob[8:16],dtype='u1'),bitorder='little')
 f=Code(n,K,2,'scalar',blob[16:]).read()
 return alpha,signs,f

def lexical_apply(postings,diag,b):
 # No dense background matrix is needed on the receiving side.
 return (postings@(postings.T@np.ascontiguousarray(b.T))).T-b*diag

def apply_code(blob,postings,diag,b):
 alpha,signs,f=read_blob(blob,len(diag))
 return alpha*lexical_apply(postings,diag,b)+((b@f)*signs)@f.T

def error(norm_A,Ay,f,signs):
 q=f.T@f
 cross=(f*Ay).sum(0)@signs
 selfnorm=((q*q)@signs)@signs
 val=norm_A-2.*cross+selfnorm
 assert val>=-1.e-6
 return max(float(val),0.)

def basis(A,k=K):
 v=np.random.default_rng(97027).normal(size=len(A))
 val,vec=eigsh(A,k=k,which='LM',v0=v,tol=1.e-9)
 order=np.argsort(-np.abs(val),kind='stable')
 val=val[order];vec=orient(vec[:,order])
 test=np.linalg.norm(A@vec-vec*val)/max(1.e-9,np.linalg.norm(val))
 assert test<1.e-6
 return vec*np.sqrt(abs(val))[None,:],np.sign(val),float(test),val

def run(task):
 base,q,gold,meta,fields=split(task)
 t=Text(base['docs'],q,True)
 trial=Evaluation(base['doc_ids'],gold,fields,meta)
 n=t.n
 assembly=time.process_time()
 T=normalize(t.y.astype('d'))
 diag=np.asarray(T.multiply(T).sum(1)).ravel()
 R=(T@T.T).toarray()
 np.fill_diagonal(R,0.)
 norms=sq(R)
 assert norms>0.
 common=time.process_time()-assembly
 checks=[]
 progress(task,'known postings')
 for old in ('mini','e5'):
  begin=time.process_time()
  _,y=factors(old_docs(base,task,256,old))
  A=y@y.T
  total=sq(A)
  alpha=np.einsum('ij,ij->',A,R)/norms
  assert abs(alpha)>1.e-12
  pfull=y[:,:64].copy()
  p=scalar(pfull,2).read()
  loss_p=error(total,A@p,p,np.ones(64))
  loss_pf=error(total,A@pfull,pfull,np.ones(64))
  prepared=time.process_time()-begin
  start=time.process_time()
  A-=alpha*R
  rem=sq(A)
  assert abs(rem-(total-alpha*alpha*norms))<1.e-7
  fresh,signs,test,eig=basis(A)
  loss_f=error(rem,A@fresh,fresh,signs)
  assert abs(loss_f-(rem-eig@eig))<1.e-5
  blob=residual_blob(alpha,signs,fresh)
  alpha2,restored,f=read_blob(blob,n)
  assert alpha==alpha2 and np.array_equal(signs,restored)
  loss_c=error(rem,A@f,f,signs)
  build=time.process_time()-start
  del A
  check=t.b[:5].astype('d')
  explicit=alpha*(check@R)+((check@f)*signs)@f.T
  predicted=apply_code(blob,T,diag,check)
  gap=np.max(abs(explicit-predicted))
  assert gap<1.e-8
  p4=scalar(y[:,:32],4).read()
  p1=scalar(y[:,:128],1).read()
  evaluate=time.process_time()
  for i,ix in rows(len(q)):
   b=t.b[ix].astype('d');prior=Z(t.b[ix])
   r=lexical_apply(T,diag,b)
   raw=(b@p)@p.T
   contrib=((b@f)*restored)@f.T
   for name,h in [('residual',alpha*r+contrib),('residual_32',alpha*r+((b@fresh)*signs)@fresh.T),
                  ('direct',raw),('direct_32',(b@pfull)@pfull.T),('direct_4',(b@p4)@p4.T),('direct_1',(b@p1)@p1.T),
                  ('add',raw+alpha*r),('mean_bg',Z(raw)+Z(r)),('removed',contrib)]:
    trial.add(old+'_'+name,prior+Z(h),i)
   if old=='mini':trial.add('background',prior+Z(r),i)
  elapsed=time.process_time()-evaluate
  checks.append(dict(task=task,old=old,n=n,code_bytes=len(blob),direct_bytes=len(scalar(pfull,2).payload),
                     alpha=alpha,negative=int((signs<0).sum()),gap=gap,relative_eig_error=test,
                     rel_sq_direct=loss_p/total,rel_sq_residual=loss_c/total,rel_sq_direct_cont=loss_pf/total,
                     rel_sq_residual_cont=loss_f/total,background_cpu=common,raw_cpu=prepared,fit_cpu=build,
                     evaluate_cpu=elapsed,digest=hashlib.sha256(blob).hexdigest()))
  gc.collect()
  progress(task,old,'residual')
 emit_csv(ROOT/f'{task}_residual_cost.csv',checks)
 trial.write(ROOT/f'{task}_residual.npz')

if __name__=='__main__':
 for task in sys.argv[1:] or TASKS:
  if not (ROOT/f'{task}_residual.npz').exists():run(task);gc.collect()
