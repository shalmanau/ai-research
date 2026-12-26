"""Reproducible high-precision controls. Run via kaggle_controls.py or locally."""
from pathlib import Path
import tempfile,hashlib,time,sys,os,json,gzip,concurrent.futures,shutil,multiprocessing as mp
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
 os.environ[key]='1'
import numpy as np
from blind import *
import ablate,stabilized,tuned,goat,convex
def subgraph(l,dev,n,cohort=0):
 if dev:
  x,y,j,u=pair(l,n=n)
  v=u[j]
 elif cohort==0 and n==512:
  x,y,u,v=datasets(l,0,1.0)
 else:
  X=read('massive',l,'test');Y=read('massive','en','test')
  ids=np.array([int(a['id']) for a in X]);assert np.array_equal(ids,np.array([int(a['id']) for a in Y]))
  base=np.random.default_rng(8329).permutation(len(Y))[cohort*512:cohort*512+n]
  a=np.random.default_rng(204655+cohort).permutation(base)
  b=np.random.default_rng(571903+cohort).permutation(base)
  x=[X[j]['text'] for j in a];y=[Y[j]['text'] for j in b];u=ids[a];v=ids[b]
 assert len(set(u)&set(v))==n==len(x)==len(y)
 G,L=features(x);H,M=features(y)
 return G,H,L,M,u,v
def devtask(t):
 n,l,s,lam,smoke=t
 G,H,L,M,u,v=subgraph(l,True,n)
 init=sink(graph_seed(G,H,L,M)) if s else None
 P,meta,_=stabilized.exact(G,H,lam=lam,init=init,mx=2 if smoke else 40)
 return dict(language=l,seed=s,lam=lam,size=n,**meta,score=evaluate('direct',P,u,v,{})['score'],score_opt=evaluate('projected',assignment(P),u,v,{})['score'])
def selection(n,rows,grid):
 return [max(grid,key=lambda lam:np.mean([z['score'] for z in rows if z['size']==n and z['seed']==s and z['lam']==lam])) for s in (0,1)]
def testtask(t):
 lang,n,cohort,choices,smoke=t
 G,H,L,M,u,v=subgraph(lang,False,n,cohort)
 arrays=dict(source=u,target=v);rows=[];tic=time.perf_counter()
 root=Path('results')/('extra'+str(n)+'_'+str(cohort))
 root.mkdir(exist_ok=True,parents=True)
 def append(k,P,meta=None):
  meta={} if meta is None else meta
  row=dict(language=lang,size=n,cohort=cohort,**meta,**evaluate(k,P,u,v,arrays))
  rows.append(row)
 S=graph_seed(G,H,L,M)
 append('propagate',align(S,G,H))
 append('graphonly',blind(G,H))
 A=norm(G);B=norm(H);P=sink(S)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 append('qap_seed',P)
 if (n==512 and cohort==0) or smoke:
  for name,Q in ablate.changes(S,G,H):
   append(name,Q)
   if name=='step24':assert np.array_equal(arrays['step24_left'],arrays['propagate_left'])
 for s,lam in enumerate(choices):
  V,meta,_=stabilized.exact(G,H,lam=lam,init=sink(S) if s else None,mx=2 if smoke else 40)
  key='gw_tuned'+('_warm' if s else '')
  append(key,V,meta);append(key+'_opt',assignment(V),meta)
 warm,err,*_=stabilized.balance(S.astype('float64'))
 if err>=1e-4:print('warm marginal residual',lang,err,flush=True)
 for kind in ('raw','adj','centered'):
  A=goat.similarity(G,kind);B=goat.similarity(H,kind)
  for s,init in enumerate((None,warm)):
   P,meta=goat.goat(A,B,init)
   append('goat_'+kind+('_warm' if s else ''),assignment(P),meta)
 P,meta=convex.solve_cks(G,H,mx=20 if smoke else 10000)
 append('convex_raw',P,meta);append('convex',assignment(P),meta)
 np.savez_compressed(root/(lang+'.npz'),**arrays)
 (root/(lang+'.json')).write_text(json.dumps(rows,indent=2))
 return dict(language=lang,size=n,cohort=cohort,seconds=time.perf_counter()-tic,cks_steps=meta['steps'],cks_stopped=meta['stopped'])
def run(smoke=False,workers=4):
 tic=time.perf_counter()
 import fetch
 from importlib.metadata import version
 langs=LANGS if not smoke else ['de']
 validation=tuned.DEV_LANGS if not smoke else ['de']
 sizes=[(512,0),(256,0),(512,2)] if not smoke else [(144,0)]
 grid=tuned.GRID if not smoke else [2e-4]
 parts=[(l,'test') for l in ['en']+langs]+[(l,'validation') for l in ['en']+validation]
 def get(z):
  l,sp=z
  for i in range(5):
   try:
    rows=read('massive',l,sp);assert len(rows)==(2974 if sp=='test' else 2033)
    p=fetch.P/f'massive-{l}-{sp}.json.gz'
    return p.name,hashlib.sha256(p.read_bytes()).hexdigest()
   except Exception:
    if i==4:raise
    time.sleep(2**i)
 with concurrent.futures.ThreadPoolExecutor(4) as threads:hashes=dict(threads.map(get,parts))
 manifest=dict(python=sys.version,versions={m:version(m) for m in ['numpy','scipy','tokenizers','requests']},hashes=hashes,workers=workers,smoke=smoke)
 print('inputs checked',manifest['versions'],len(hashes),flush=True)
 stabilized.audit();goat.validate();convex.verify()
 with mp.get_context('fork').Pool(workers) as pool:
  dev=[(n,l,s,lam,smoke) for n in sorted(set(k for k,_ in sizes)) for l in validation for s in (0,1) for lam in grid]
  rows=[]
  for i,z in enumerate(pool.imap_unordered(devtask,dev),1):
   rows.append(z)
   if i%10==0:print('validation',i,len(dev),round(time.perf_counter()-tic,1),flush=True)
  rows.sort(key=lambda z:(z['size'],z['language'],z['seed'],z['lam']))
  path=Path('results');path.mkdir(exist_ok=True)
  (path/'extra_validation.json').write_text(json.dumps(rows,indent=2))
  chosen={str(n):selection(n,rows,grid) for n,_ in sizes};manifest['selected']=chosen
  print('selected',chosen,flush=True)
  test=[(l,n,c,chosen[str(n)],smoke) for n,c in sizes for l in langs]
  report=[]
  for i,z in enumerate(pool.imap_unordered(testtask,test),1):
   report.append(z);print('control',i,len(test),z,round(time.perf_counter()-tic,1),flush=True)
 manifest['test_runtime']=report;manifest['seconds']=time.perf_counter()-tic
 (Path('results')/'extra_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run('smoke' in sys.argv,int(os.environ.get('CONTROL_WORKERS',1)))
