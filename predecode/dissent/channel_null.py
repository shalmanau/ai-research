"""Infer a weak alignment signal directly from a correlation matrix's bottom eigenspace."""
from channel_anchor import Solver,zscore
from channels import *
from channel_scale import FOLDER
from channel_edge_eval import EVAL
from channel_anchor import OUT as ANCHORS
from scipy.stats import rankdata
from scipy.special import ndtri
from safetensors import safe_open
from collections import defaultdict
from functools import lru_cache
SAVE=Path('results/channel_null');SAVE.mkdir(exist_ok=True,parents=True)
REG=('small','second','third','full','noise')
def graph_features(K):
 k=K.astype('d')
 mu,V=np.linalg.eigh(k);q=V[:,0]
 M=k+(np.median(mu)-mu[0])*q[:,None]*q[None,:]
 d=np.sqrt(np.diag(M));M=M/d[None,:]/d[:,None]
 lifted=np.linalg.eigh(M)[1][:,0]
 features={'null':np.abs(q),'largest':np.abs(V[:,-1]),'row_norm':np.linalg.norm(K,axis=1),'lifted':np.abs(lifted),
           'null_rank':ndtri((rankdata(np.abs(q))-.5)/len(q))}
 for w in [2,4,8]:features['bottom'+str(w)]=np.linalg.norm(V[:,:w],axis=1)
 return features,mu,V
def solve_only(K,H,seed):
 L,_,_=graph_features(K);R,_,_=graph_features(H)
 solver=Solver(K,H)
 maps={}
 for name,x in L.items():
  y=R[name]
  prior=-2*(zscore(x)[:,None]-zscore(y)[None,:])**2
  maps[name]=solver.prior(prior)
 a=np.argsort(L['null'],kind='stable');b=np.argsort(R['null'],kind='stable')
 pi=np.empty(D,'int64');pi[a]=b;maps['sorted']=pi
 y=np.random.default_rng(seed).permutation(R['null'])
 maps['shuffled']=solver.prior(-2*(zscore(L['null'])[:,None]-zscore(y)[None,:])**2)
 return maps
def corr(x,y):
 return float(np.corrcoef(x,y)[0,1])
@lru_cache(maxsize=1)
def params():
 path=Path('../cache/multilingual-e5-small/model.safetensors')
 import hashlib
 with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
 prefix='encoder.layer.11.output.LayerNorm.'
 with safe_open(str(path),framework='numpy') as f:
  g=f.get_tensor(prefix+'weight').astype('d')
  b=f.get_tensor(prefix+'bias').astype('d')
 assert g.shape==b.shape==(D,) and np.all(g!=0)
 return g,b
def probe(K,X,index):
 features,mu,V=graph_features(K)
 g,b=params()
 std=X.astype('d').std(0)
 v=std/g[index];v/=np.linalg.norm(v)
 q=V[:,0]
 # Orientation is available only in these model-specific checks.
 d=dict(bias_sum=np.sum(b/g),min_gain=np.min(np.abs(g)),eval0=mu[0],eval1=mu[1],eval7=mu[7],
        dgamma_cos=np.abs(v@q),rayleigh=v@K@v,first8_mass=np.linalg.norm(v@V[:,:8])**2,
        dgamma_magnitude=corr(np.abs(q),np.abs(v)),std_correlation=corr(np.abs(q),std),
        std_rank_corr=corr(rankdata(np.abs(q)),rankdata(std)),std_row_norm=corr(features['row_norm'],std))
 return d,features
def calibrated(e,l,r):
 if r not in ('second','third'):
  X,U,ids,cal,perm,meta=matching_inputs(e,l,r)
  with np.load(DEST/f'{l}_{r}.npz') as f:
   assert np.array_equal(f['calibration'],cal) and np.array_equal(f['permutation'],perm)
   mid=f['map_mid']
  return X,U,ids,cal,perm,mid
 i=1 if r=='second' else 2
 with np.load(FOLDER/f'{l}_{i}.npz') as f:
  ids,cal,p=f['source'],f['target'],f['permutation'];mid=f['map_mid']
 span=slice(512*i,512*(i+1))
 assert np.array_equal(cal,e[l+'_train_ids'][span]) and np.array_equal(ids,e['en_dose_ids'])
 return e['en_dose'],e[l+'_train'][span][:,p].copy(),ids,cal,p,mid
def one(e,l,r):
 path=SAVE/f'{l}_{r}.npz'
 if path.exists():return
 start=time.process_time()
 X,U,ids,cal,p,mid=calibrated(e,l,r)
 assert not set(ids)&set(cal)
 K,H=c.corr(X),c.corr(U)
 maps=solve_only(K,H,13573+499*REG.index(r)+LANGS.index(l))
 # No parameters, means, indices or activation magnitudes enter solve_only.
 # Only here we align hidden dimensions and read the trained gains.
 left,L=probe(K,X,np.arange(D));right,R=probe(H,U,p)
 inv=np.argsort(p)
 diagnostic={**{'src_'+k:x for k,x in left.items()},**right}
 for method in L:diagnostic['aligned_'+method]=corr(L[method],R[method][inv])
 diagnostic['aligned_std']=corr(X.std(0),U.std(0)[inv])
 diagnostic['aligned_mean']=corr(X.mean(0),U.mean(0)[inv])
 maps['mid']=mid
 if r in ('small','noise'):
  with np.load(EVAL/path.name) as f:
   assert np.array_equal(p,f['permutation']);maps['joint']=f['map_joint']
  with np.load(ANCHORS/path.name) as f:
   assert np.array_equal(p,f['permutation']);maps['std_prior']=f['map_std_prior']
 record=dict(source=ids,target=cal,permutation=p,diagnostic=json.dumps(diagnostic))
 scores={}
 for m,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(D))
  record['map_'+m]=pi.astype('int16');scores[m]=int(sum(p[pi]==np.arange(D)))
 if r=='small':
  with np.load(DEST/path.name) as orig:
   T=e[l+'_test'];assert np.array_equal(orig['test'],e[l+'_test_ids'])
   record.update({k:orig[k] for k in ('test','gold','original')})
   memo={tuple(np.arange(D)):orig['original'],tuple(p):orig['pred_broken']}
   for m in ['null','null_rank']:
    idx=p[maps[m]];key=tuple(idx)
    if key not in memo:memo[key]=classify(T[:,idx].copy(),X,train_head()[0])
    record['pred_'+m]=memo[key]
 np.savez_compressed(path,**record)
 print(l,r,round(time.process_time()-start,1),round(right['dgamma_cos'],4),round(right['std_correlation'],4),scores,flush=True)
def aggregate():
 stats=[];allrows=[];views=[];tasks=[];grouped=defaultdict(list)
 for r in REG:
  for l in LANGS:
   file=SAVE/f'{l}_{r}.npz'
   if not file.exists():continue
   with np.load(file) as f:z=dict(f)
   assert not set(z['source'])&set(z['target'])
   details=json.loads(str(z['diagnostic']));views.append(dict(language=l,condition=r,**details))
   for name in sorted(v[4:] for v in z if v.startswith('map_')):
    pi=z['map_'+name];assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(sum(z['permutation'][pi]==np.arange(D)))
    allrows.append(dict(language=l,condition=r,method=name,hits=hit,channels=D))
    grouped[r,name].append(hit)
    if r in ('small','second','third') and name not in ('joint','std_prior'):grouped['all512',name].append(hit)
    if 'pred_'+name in z:
     y=z['pred_'+name]
     if hit==D:assert np.array_equal(y,z['original'])
     for j,t in enumerate(TASKS):tasks.append(dict(language=l,task=t,method=name,n=len(y[j]),correct=int(sum(y[j]==z['gold'][j])),agreement=int(sum(y[j]==z['original'][j]))))
 for (r,m),v in grouped.items():
  stats.append(dict(condition=r,method=m,runs=len(v),hits=sum(v),channels=D*len(v),fraction=np.mean(v)/D,perfect=sum(x==D for x in v)))
 for r in REG+('all512',):
  print(r,{x['method']:(round(x['fraction']*100,2),x['perfect'],x['runs']) for x in stats if x['condition']==r},flush=True)
 dump('channel_null_rows',allrows);dump('channel_null_summary',stats);dump('channel_null_mechanism',views);dump('channel_null_tasks',tasks)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   for r in REG:
    for l in LANGS:
     if flags and l not in flags:continue
     one(e,l,r)
 aggregate()
