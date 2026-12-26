"""Estimate a matching prior and a correlation from each uncentered second moment."""
from channel_anchor import Solver,zscore
from channel_null import calibrated,ANCHORS
from channels import *
from repair_order import inspect
from collections import defaultdict
MSAVE=Path('results/channel_moment');MSAVE.mkdir(exist_ok=True,parents=True)
SIZES=(64,128,256,512)
ORIG={('512',0):'small',('1536',0):'full',('noise',0):'noise'}
def moment(X):
 Z=X.astype('d')
 return (Z.T@Z/len(X)).astype('f')
def diagonal(C):
 t=np.sqrt(C.diagonal().clip(min=1.e-12))
 return (C/t[:,None]/t[None,:]).clip(-1,1).astype('f')
def decomposition(S):
 eig,U=np.linalg.eigh(S.astype('d'));m=np.sqrt(eig[-1])*U[:,-1]
 if m[np.argmax(abs(m))]<0:m=-m
 return m,diagonal(S-np.outer(m,m)),float(eig[-1]/eig.sum())
def penalty(a,b):
 return -2*(zscore(a)[:,None]-zscore(b)[None,:])**2
def infer(S,T):
 # The only arguments are two uncentered second moment matrices.
 a,K,peak_A=decomposition(S);b,H,peak_B=decomposition(T)
 A=[c.standardize(x) for x in c.channels(K)]
 B=[c.standardize(x) for x in c.channels(H)]
 solver=Solver(K,H)
 maps={};fit={};proposals={}
 for sign in (1,-1):
  p=solver.prior(penalty(a,sign*b))
  proposals[sign]=p
  fit[sign]=float(np.mean([np.sum(X*Y[np.ix_(p,p)],dtype='d')/len(p) for X,Y in zip(A,B)]))
 sign=max((1,-1),key=fit.get)
 maps['peak']=proposals[sign]
 maps['other_sign']=proposals[-sign]
 maps['deflated']=solver.prior(0.)
 maps['uncentered']=Solver(diagonal(S),diagonal(T)).prior(0.)
 p=np.empty(len(a),'int64');p[np.argsort(abs(a),kind='stable')]=np.argsort(abs(b),kind='stable')
 maps['sort_magnitude']=p
 stats=dict(orientation=sign,fit_plus=fit[1],fit_minus=fit[-1],source_peak_fraction=peak_A,peak_fraction=peak_B)
 return maps,stats,(a,b,K,H)
def corr(A,B):
 return float(np.sum(A*B,dtype='d')/(np.linalg.norm(A)*np.linalg.norm(B)))
def setup(e,l,r,j):
 # Reuse the same 512 matrices and orders, with fresh orders below 512.
 if (r,j) in ORIG:case=ORIG[r,j]
 else:case=('small','second','third')[j]
 X,U,train,cal,p,mid=calibrated(e,l,case)
 if r not in ('512','1536','noise'):
  n=int(r)
  fresh=np.random.default_rng(12849+37*LANGS.index(l)+5*j+SIZES.index(n)).permutation(D)
  U=U[:n][:,np.argsort(p)][:,fresh].copy();p=fresh;cal=cal[:n]
  mid=None
 return X,U,train,cal,p,mid
def one(e,l,r,j):
 f=MSAVE/f'{l}_{r}_{j}.npz'
 if f.exists():return
 start=time.process_time()
 X,U,ids,cal,p,mid=setup(e,l,r,j)
 assert not set(ids)&set(cal)
 maps,stats,(a,b,K,H)=infer(moment(X),moment(U))
 # Stronger-access and original-correlation controls are separate.
 C=c.corr(X);Dmat=c.corr(U)
 alt=Solver(C,Dmat)
 maps['mean_true']=alt.prior(penalty(X.mean(0),U.mean(0)))
 maps['mid']=mid if mid is not None else alt.prior(0.)
 # Diagnostics use the true mean and the raw activation correlation only now.
 mask=~np.eye(len(p),dtype=bool)
 stats.update(source_cos=abs(corr(a,X.mean(0))),target_cos=abs(corr(b,U.mean(0))),
              source_R_cos=corr(K[mask],C[mask]),target_R_cos=corr(H[mask],Dmat[mask]))
 record=dict(training=ids,calibration=cal,permutation=p,diagnostic=json.dumps(stats))
 scores={}
 for m,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(len(p)))
  record['map_'+m]=pi.astype('int16');scores[m]=int(sum(p[pi]==np.arange(len(p))))
 if (r,j) in ORIG:
  cond=ORIG[r,j];name=f'{l}_{cond}.npz'
  with np.load(DEST/name) as orig:
   T=e[l+'_test'];assert np.array_equal(orig['test'],e[l+'_test_ids'])
   record.update({k:orig[k] for k in ('test','gold','original')})
   memo={tuple(np.arange(len(p))):orig['original'],tuple(p):orig['pred_broken']}
   for m in ['peak','deflated','mean_true']:
    idx=p[maps[m]];key=tuple(idx)
    if key not in memo:memo[key]=classify(T[:,idx].copy(),X,train_head()[0])
    record['pred_'+m]=memo[key]
  if cond in ('small','noise'):
   with np.load(ANCHORS/name) as old:
    assert np.array_equal(maps['mean_true'],old['map_mean_prior'])
    assert np.array_equal(record['pred_mean_true'],old['pred_mean_prior'])
 np.savez_compressed(f,**record)
 print(l,r,j,round(time.process_time()-start,1),round(stats['target_cos'],6),scores,flush=True)
def aggregate():
 summary=[];rows=[];class_rows=[];tasks=[];g=defaultdict(list);counts=defaultdict(list)
 for r,j in groups():
  for l in LANGS:
   f=MSAVE/f'{l}_{r}_{j}.npz'
   if not f.exists():continue
   with np.load(f) as z:d=dict(z)
   stats=json.loads(str(d['diagnostic']));p=d['permutation']
   assert not set(d['training'])&set(d['calibration'])
   counts[l,r].append(set(d['calibration']))
   for m in sorted(key[4:] for key in d if key.startswith('map_')):
    pi=d['map_'+m]
    assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(sum(p[pi]==np.arange(D)))
    rows.append(dict(language=l,condition=r,subset=j,method=m,hits=hit,channels=D,**stats))
    g[r,m].append(hit)
    if 'pred_'+m in d:
     y=d['pred_'+m]
     if hit==D:assert np.array_equal(y,d['original'])
     for k,t in enumerate(TASKS):class_rows.append(dict(language=l,condition=r,subset=j,method=m,task=t,n=len(y[k]),correct=int(sum(y[k]==d['gold'][k])),same=int(sum(y[k]==d['original'][k]))))
 for block in counts.values():
  assert len(set.union(*block))==sum(map(len,block))
 for (r,m),v in g.items():
  summary.append(dict(condition=r,method=m,runs=len(v),channels=D*len(v),hits=sum(v),fraction=np.mean(v)/D,perfect=sum(x==D for x in v)))
 for r in ('64','128','256','512','1536','noise'):
  print(r,{q['method']:(round(q['fraction']*100,2),q['perfect'],q['runs']) for q in summary if q['condition']==r},flush=True)
 for r,m,t in sorted(set((q['condition'],q['method'],q['task']) for q in class_rows)):
  pool=[x for x in class_rows if (x['condition'],x['method'],x['task'])==(r,m,t)]
  totals={k:sum(row[k] for row in pool) for k in ('n','correct','same')}
  tasks.append(dict(condition=r,subset=0,method=m,task=t,languages=len(pool),**totals,accuracy=totals['correct']/totals['n'],agreement=totals['same']/totals['n']))
 dump('channel_moment_summary',summary);dump('channel_moment_rows',rows);dump('channel_moment_predictions',class_rows);dump('channel_moment_tasks',tasks)
def groups():
 return list(ORIG)+[(str(k),j) for k in SIZES[::-1] for j in range(3) if (str(k),j) not in ORIG]
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   for r,j in groups():
    for l in LANGS:
     if flags and l not in flags:continue
     one(e,l,r,j)
 aggregate()
