"""Analytic static last-block F16 graph. Optional uniform-reference hybrids are marked separately."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
from channel_boundary import LANGUAGES,frames,save,Solver,result,graph_accept,decode,encode
from channel_synthetic import OUT as SYN,PACKETS,read_packet,ROOT,D
from moment_order import orient,relative_features
import csv,hashlib,time
OUT=Path('results/channel_odd_packet');OUT.mkdir(exist_ok=True,parents=True)
def source():
 file=ROOT/'model.safetensors'
 with file.open('rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()=='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
 with safe_open(str(file),framework='numpy') as f:
  def w(x):return f.get_tensor('encoder.layer.11.'+x).astype('d')
  g=w('attention.output.LayerNorm.weight');gamma=w('output.LayerNorm.weight')
  V=w('output.dense.weight');W=w('intermediate.dense.weight')
 B=np.linalg.qr(np.ones((D,1)),mode='complete')[0][:,1:]
 J=((B.T+.5*(B.T@V)@W)*g)@B
 s,U=np.linalg.eigh(J@J.T);assert min(s)>0.
 M=gamma[:,None]*(B@J)
 sd=np.linalg.norm(M,axis=1)
 K=(M/sd[:,None])@(M/sd[:,None]).T
 exact=descriptor(K)
 V=B@U[:,:2]
 prior=proxy(sd/gamma,V)
 wire=encode(K,'f16')
 assert len(wire)==147840
 return wire,exact,prior,V
def proxy(w,V):return relative_features(orient(np.linalg.qr(w[:,None]*np.column_stack((np.ones(D),V)))[0])[0])
def descriptor(K):return relative_features(orient(np.linalg.eigh(K.astype('d'))[1][:,:3])[0])
def run():
 wire,exact,prior,V=source()
 (OUT/'static.bin').write_bytes(wire)
 K=decode(wire,'f16');static=descriptor(K)
 A=read_packet(SYN/'uniform12.npz');uniform=descriptor(A)
 Q=np.linalg.eigh(A.astype('d'))[1][:,:3]
 estimate=proxy(Q@Q.sum(0),V)
 methods={'static':('static',static),'plain':('static',None),'exact':('static',exact),'proxy':('static',prior),'hybrid_graph':('uniform',prior),'hybrid_scale':('uniform',estimate),'hybrid_descriptor':('static',uniform)}
 rows=[]
 for l in ['ru','ko']+[k for k in LANGUAGES if k not in ('ru','ko')]:
  if l not in ('ru','ko') and max(sum(r['hits'] for r in rows if r['method']==m and r['language'] in ('ru','ko')) for m in methods)<384:break
  start=time.process_time()
  P=PACKETS/(l+'_main.npz')
  H=read_packet(P);y=frames(H,False)[0]['moment3']
  sol={'static':Solver(K,H),'uniform':Solver(A,H)}
  pred={};diag={}
  for m,(tag,features) in methods.items():
   solver=sol[tag]
   pred[m]=result(solver,features,y)
   diag[m]=graph_accept(solver.A,solver.B,pred[m])
  with np.load(P) as c:p=c['permutation']
  for m,(tag,x) in methods.items():
   ok,fit=diag[m];hits=int((p[pred[m]]==np.arange(D)).sum())
   rows.append(dict(language=l,method=m,graph=tag,rms_uniform=np.sqrt(np.mean((x-uniform)**2)) if x is not None else '',hits=hits,slots=D,perfect=int(hits==D),accepted=int(ok),false_accept=int(ok and hits<D),fit=fit))
  save(OUT/(l+'.npz'),permutation=p,**pred)
  print(l,round(time.process_time()-start,1),[r['hits'] for r in rows if r['language']==l],flush=True)
 with (OUT.parent/'channel_odd_packet_rows.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Methods',list(methods))
 print('Records',len(rows))
if __name__=='__main__':run()
