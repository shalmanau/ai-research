"""Cross-domain q-ratio priors. Select once on RU, KO using their hidden channel IDs."""
from channel_replicate import *
from channel_anchor import Solver,zscore
import itertools
from collections import defaultdict
DEV=['ru','ko']
HELD=[l for l in LANGMAP if l not in DEV]
TARGET=Path('results/channel_shift')
TARGET.mkdir(exist_ok=True,parents=True)
TRIALS=[(m,k) for m in ['abs_ratio','abs_raw','ratio','raw','mixed_ratio','mixed_raw'] for k in (2,8,32)]
def spectral(K):
 E,V=np.linalg.eigh(K.astype('d'))
 q1,q2,q3=V[:,:3].T
 r2=q2/np.maximum(abs(q1),1.e-6);r3=q3/np.maximum(abs(q1),1.e-6)
 d={'q1':abs(q1),'q2':q2,'q3':q3,'r2':r2,'r3':r3}
 return d
def feature(d,method):
 x,y=(d['r2'],d['r3']) if method.endswith('ratio') else (d['q2'],d['q3'])
 if method.startswith('abs'):return np.stack([zscore(abs(x)),zscore(abs(y))])
 if method.startswith('mixed'):return np.stack([zscore(d['q1']),zscore(x),zscore(y)])
 return np.stack([zscore(x),zscore(y)])
def propose(solver,A,B,method,k,perm=None):
 a=feature(A,method);b=feature(B,method)
 if perm is not None:b=b[:,perm]
 choices=[(1,1)] if method.startswith('abs') else itertools.product([1,-1],repeat=2)
 best=None
 for u,v in choices:
  y=b.copy();y[-2]*=u;y[-1]*=v
  L=-k*np.sum((a[:,:,None]-y[:,None,:])**2,axis=0)
  P=c.sink(solver.v+L)
  fit=np.sum(P*(solver.A@P@solver.B.T),dtype='d')
  if best is None or fit>best[0]:best=(fit,L,P,(u,v))
 fit,L,P,orient=best
 p=solver.prior(L)
 return p,fit,orient,L,P
def load_case(e,tat,l,r):
 with np.load(OUT/f'{l}_{r}_0.npz') as raw:z=dict(raw)
 assert len(z['target'])==512 and np.array_equal(e['en_dose_ids'],z['source'])
 if r=='matched':
  lookup={j:i for i,j in enumerate(e[l+'_train_ids'])}
  T=e[l+'_train'][[lookup[v] for v in z['target']]]
 else:T=tat[LANGMAP[l]+'_x'][z['target']]
 U=T[:,z['permutation']].copy()
 K=c.corr(e['en_dose']);H=c.corr(U)
 return z,Solver(K,H),spectral(K),spectral(H)
def hit(z,pi):
 assert np.array_equal(np.sort(pi),np.arange(D))
 return int(sum(z['permutation'][pi]==np.arange(D)))
def develop(e,tat):
 scores=defaultdict(list);rows=[]
 for l in DEV:
  path=TARGET/f'dev_{l}.npz'
  z,s,a,b=load_case(e,tat,l,'tat')
  results={}
  if not path.exists():
   for i,(tag,k) in enumerate(TRIALS):
    start=time.process_time()
    pi,fit,orient,L,P=propose(s,a,b,tag,k)
    results['map_'+str(i)]=pi;results['fit_'+str(i)]=fit;results['sign_'+str(i)]=orient
    results['init_'+str(i)]=c.mapping(P)
    print(l,tag,k,hit(z,pi),hit(z,c.mapping(P)),round(fit,4),orient,round(time.process_time()-start,1),flush=True)
   np.savez_compressed(path,**results)
  with np.load(path) as bank:
   for i,(tag,k) in enumerate(TRIALS):
    count=hit(z,bank['map_'+str(i)])
    scores[i].append(count)
    sign=bank['sign_'+str(i)]
    rows.append(dict(language=l,trial=i,prior=tag,weight=k,hits=count,channels=D,initial=hit(z,bank['init_'+str(i)]),fit=float(bank['fit_'+str(i)]),sign2=int(sign[0]),sign3=int(sign[1])))
 winner=max(range(len(TRIALS)),key=lambda i:(sum(scores[i]),min(scores[i])))
 print('Selected',winner,TRIALS[winner],scores[winner],flush=True)
 dump('channel_shift_dev',rows)
 Path('results/channel_shift_choice.json').write_text(json.dumps(dict(trial=winner,method=TRIALS[winner],dev=DEV,held=HELD),indent=2))
 return winner
def evaluate(e,tat,l,r,winner):
 path=TARGET/f'{l}_{r}.npz'
 if path.exists():
  with np.load(path) as old:assert old['selected']==winner
  return
 start=time.process_time()
 z,s,a,b=load_case(e,tat,l,r)
 tag,k=TRIALS[winner]
 pi,fit,orient,L,P=propose(s,a,b,tag,k)
 shuffle=np.random.default_rng(81557+75*LANGS.index(l)).permutation(D)
 shifted=propose(s,a,b,tag,k,shuffle)[0]
 # The resulting assignments are now frozen, all remaining access is for evaluation.
 maps=dict(proposed=pi,cost=c.mapping(L),initial=c.mapping(P),scrambled=shifted)
 for m in ['weak2','mid','second']:maps[m]=z['map_F32_'+m]
 if l in DEV and r=='tat':
  with np.load(TARGET/f'dev_{l}.npz') as raw:assert np.array_equal(pi,raw['map_'+str(winner)])
 p=z['permutation'];inv=np.argsort(p)
 S=s.A@s.B[np.ix_(inv,inv)].T
 info=dict(fit=fit,orientation2=orient[0],orientation3=orient[1],oracle_row=float(np.mean(S.argmax(1)==np.arange(D))),oracle_assignment=hit(z,inv[c.mapping(S)])/D,oracle_cosine=float(S.diagonal().mean()))
 for key in a:
  info['signed_'+key]=float(np.corrcoef(a[key],b[key][inv])[0,1])
  info['abs_'+key]=float(np.corrcoef(abs(a[key]),abs(b[key][inv]))[0,1])
 data={key:z[key] for key in ('source','target','permutation','test','gold','original','fresh')}
 data['selected']=winner;data['diagnostics']=json.dumps(info)
 obs=e[l+'_test'][:,p].copy()
 assert np.array_equal(z['test'],e[l+'_test_ids'])
 cache={tuple(np.arange(D)):z['original']}
 for m in ('mid','weak2'):cache[tuple(p[maps[m]])]=z['pred_F32_'+m]
 counts={}
 for m,q in maps.items():
  counts[m]=hit(z,q)
  key=tuple(p[q])
  if key not in cache:cache[key]=classify(obs[:,q].copy(),e['en_dose'],train_head()[0])
  data['map_'+m]=q.astype('int16');data['pred_'+m]=cache[key]
 np.savez_compressed(path,**data)
 print(l,r,tag,k,round(time.process_time()-start,1),counts,flush=True)
def aggregate(winner):
 tasks=[];metrics=[];summary=[];g=defaultdict(list);effects={};ci=[]
 for l in DEV+HELD:
  for r in ('tat','matched'):
   path=TARGET/f'{l}_{r}.npz'
   if not path.exists():continue
   with np.load(path) as f:z=dict(f)
   assert z['selected']==winner
   group='dev2' if l in DEV else 'held12'
   metrics.append(dict(language=l,condition=r,group=group,**json.loads(str(z['diagnostics']))))
   for method in sorted(x[4:] for x in z if x.startswith('map_')):
    h=hit(z,z['map_'+method]);f=z['fresh']
    for j,t in enumerate(TASKS):
     y=z['pred_'+method][j]
     ok=y==z['gold'][j];eq=y==z['original'][j]
     effects[l,r,t,method]=ok.astype('f')
     if h==D:assert eq.all()
     rec=dict(language=l,condition=r,group=group,task=t,method=method,hits=h,channels=D,n=len(ok),correct=int(sum(ok)),same=int(sum(eq)),fresh=int(sum(f)),fresh_correct=int(sum(ok&f)))
     tasks.append(rec);g[group,r,t,method].append(rec)
 w=draws(2974)
 for (group,r,t,m),block in sorted(g.items()):
  languages=[b['language'] for b in block]
  counts={key:sum(b[key] for b in block) for key in ('hits','channels','n','correct','same','fresh','fresh_correct')}
  ns=dict(group=group,condition=r,task=t,method=m,languages=len(block))
  summary.append(dict(**ns,perfect=sum(b['hits']==D for b in block),**counts,rate=counts['hits']/counts['channels'],accuracy=counts['correct']/counts['n'],agreement=counts['same']/counts['n'],fresh_accuracy=counts['fresh_correct']/counts['fresh']))
  if m!='proposed':
   d=np.stack([effects[l,r,t,'proposed']-effects[l,r,t,m] for l in languages])
   low,high=np.quantile(w@d.mean(0),[.025,.975]);ci.append(dict(**ns,delta=d.mean(dtype='d'),low=low,high=high,draws=len(w)))
  if t=='massive':print(group,r,m,counts['hits'],counts['channels'],round(100*counts['correct']/counts['n'],2),flush=True)
 dump('channel_shift_rows',tasks);dump('channel_shift_summary',summary);dump('channel_shift_mechanism',metrics);dump('channel_shift_ci',ci)
if __name__=='__main__':
 flags=sys.argv[1:]
 with np.load('../data/e5/massive_e5.npz') as e,np.load(TAT/'tatoeba_e5.npz') as tat:
  winner=develop(e,tat)
  if not flags:
   for l in DEV+HELD:
    for r in ('tat','matched'):evaluate(e,tat,l,r,winner)
  aggregate(winner)
