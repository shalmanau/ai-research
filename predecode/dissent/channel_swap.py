"""Small isospectral perturbations of E5 correlations and controls with the same norm."""
from channel_null import calibrated,Solver
from channel_anchor import zscore
from channels import *
from collections import defaultdict
SWAP=Path('results/channel_swap');SWAP.mkdir(exist_ok=True,parents=True)
GROUPS=('small','second','third')
def descriptor(K):
 d,V=np.linalg.eigh(K.astype('d'))
 return d,V,dict(second=abs(V[:,1]),bottom2=np.linalg.norm(V[:,:2],axis=1),bottom3=np.linalg.norm(V[:,:3],axis=1))
def change(K,placebo=False):
 eig,U,_=descriptor(K)
 gap=eig[2]-eig[1];i,j=(3,len(eig)-1) if placebo else (1,2)
 s=gap/(eig[j]-eig[i])
 assert 0<s<=1
 c=np.sqrt(1.-s**2)
 p,q=U[:,i],U[:,j]
 dx=(eig[j]-eig[i])*(s*s*(np.outer(p,p)-np.outer(q,q))-s*c*(np.outer(p,q)+np.outer(q,p)))
 assert np.isclose(np.linalg.norm(dx),2.**.5*gap,rtol=1.e-9)
 M=K.astype('d')+dx
 scale=np.sqrt(np.diag(M))
 return (M/scale[None,:]/scale[:,None]).astype('f')
def penalty(x,y):return -2*(zscore(x)[:,None]-zscore(y)[None,:])**2
def infer(K,H):
 A=change(K);B=change(H);C=change(H,True)
 fp=descriptor(K)[2];fq=descriptor(H)[2];fA=descriptor(A)[2];fB=descriptor(B)[2];fC=descriptor(C)[2]
 S=Solver(K,H);T=Solver(K,B);P=Solver(K,C);Dble=Solver(A,B)
 p=penalty(fp['second'],fq['second']);b=penalty(fp['second'],fB['second'])
 maps={'second':S.prior(p),'target_exchange':T.prior(b),'placebo':P.prior(penalty(fp['second'],fC['second'])),
       'both_exchange':Dble.prior(penalty(fA['second'],fB['second'])),
       'change_graph':T.prior(p),'change_prior':S.prior(b),
       'mid_exchange':T.prior(0.),'bottom3':S.prior(penalty(fp['bottom3'],fq['bottom3'])),
       'bottom3_exchange':T.prior(penalty(fp['bottom3'],fB['bottom3'])),
       'bottom2_exchange':T.prior(penalty(fp['bottom2'],fB['bottom2']))}
 raw=np.empty(D,'int64');raw[np.argsort(fp['second'])]=np.argsort(fq['second'])
 maps['sorted_second']=raw
 stats={}
 for tag,M,f in [('exchange',B,fB),('placebo',C,fC)]:
  change_norm=float(np.linalg.norm(M-H))
  stats[tag+'_norm']=change_norm;stats[tag+'_relative']=change_norm/float(np.linalg.norm(H))
  stats[tag+'_max_entry']=float(abs(M-H).max())
  for key in f:stats[tag+'_'+key+'_sim']=float(np.corrcoef(fq[key],f[key])[0,1])
 return maps,stats,(fp,fq,fA,fB,fC)
def one(e,l,r):
 f=SWAP/f'{l}_{r}.npz'
 if f.exists():return
 start=time.process_time()
 X,U,ids,cal,p,mid=calibrated(e,l,r)
 maps,stats,(fp,fq,fA,fB,fC)=infer(c.corr(X),c.corr(U))
 maps['mid']=mid
 # Everything below is evaluation only, including hidden order for descriptor correlations.
 inv=np.argsort(p)
 for key in fp:
  for tag,a,b in [('base',fp,fq),('exchange',fp,fB),('both',fA,fB),('placebo',fp,fC)]:stats[tag+'_aligned_'+key]=float(np.corrcoef(a[key],b[key][inv])[0,1])
 data=dict(training=ids,calibration=cal,permutation=p,diagnostic=json.dumps(stats))
 scores={}
 for m,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(D))
  data['map_'+m]=pi.astype('int16');scores[m]=int(sum(p[pi]==np.arange(D)))
 if r=='small':
  with np.load(DEST/f.name) as orig:z=dict(orig)
  data.update({k:z[k] for k in ('test','gold','original')})
  T=e[l+'_test']
  assert np.array_equal(z['test'],e[l+'_test_ids']) and np.array_equal(z['permutation'],p)
  cache={tuple(np.arange(D)):z['original'],tuple(p):z['pred_broken']}
  for method in ('second','target_exchange','both_exchange','placebo','bottom3_exchange'):
   idx=p[maps[method]];key=tuple(idx)
   if key not in cache:cache[key]=classify(T[:,idx].copy(),X,train_head()[0])
   data['pred_'+method]=cache[key]
 np.savez_compressed(f,**data)
 print(l,r,round(time.process_time()-start,1),round(stats['exchange_relative'],7),scores,flush=True)
def aggregate():
 rows=[];g=defaultdict(list);summary=[];tests=[];metrics=[];decisions=[];data={}
 for r in GROUPS:
  for l in LANGS:
   file=SWAP/f'{l}_{r}.npz'
   if not file.exists():continue
   with np.load(file) as f:z=dict(f)
   assert not set(z['training'])&set(z['calibration'])
   info=json.loads(str(z['diagnostic']));metrics.append(dict(language=l,condition=r,**info))
   for name in sorted(v[4:] for v in z if v.startswith('map_')):
    pi=z['map_'+name];assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(sum(z['permutation'][pi]==np.arange(D)))
    rows.append(dict(language=l,condition=r,method=name,hits=hit,channels=D))
    g[r,name].append(hit);g['all512',name].append(hit)
    if 'pred_'+name in z:
     y=z['pred_'+name]
     if hit==D:assert np.array_equal(y,z['original'])
     for j,t in enumerate(TASKS):
      ok=y[j]==z['gold'][j];same=y[j]==z['original'][j]
      data[name,t,l]=ok.astype('f')
      tests.append(dict(language=l,task=t,method=name,n=len(ok),correct=int(sum(ok)),agreement=int(sum(same))))
 for (r,m),v in g.items():
  summary.append(dict(condition=r,method=m,runs=len(v),hits=sum(v),channels=D*len(v),fraction=np.mean(v)/D,perfect=sum(x==D for x in v)))
 w=draws(2974)
 for t in TASKS:
  for m in sorted(set(x['method'] for x in tests)):
   items=[q for q in tests if q['method']==m and q['task']==t]
   group=[q['language'] for q in items]
   diff=np.stack([data[m,t,l]-data['second',t,l] for l in group])
   lo,hi=np.quantile(w@diff.mean(0),[.025,.975])
   total={k:sum(r[k] for r in items) for k in ('n','correct','agreement')}
   decisions.append(dict(task=t,method=m,languages=len(group),**total,accuracy=total['correct']/total['n'],delta=diff.mean(dtype='d'),low=lo,high=hi,draws=len(w)))
 for r in GROUPS+('all512',):print(r,{x['method']:(round(x['fraction']*100,2),x['perfect'],x['runs']) for x in summary if x['condition']==r},flush=True)
 dump('channel_swap_rows',rows);dump('channel_swap_summary',summary);dump('channel_swap_mechanism',metrics);dump('channel_swap_tasks',tests);dump('channel_swap_task_summary',decisions)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   for r in GROUPS:
    if flags and r not in flags:continue
    for l in LANGS:one(e,l,r)
 aggregate()
