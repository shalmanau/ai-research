"""Measure byte counts, reliability and eigenvector effects of graph transmission."""
from channel_shift import *
from channel_external import EXTERNAL,NEW
from channel_wire import encode,decode,cost,FORMATS
import hashlib
from functools import lru_cache
CODEC=Path('results/channel_codec')
CODEC.mkdir(exist_ok=True,parents=True)
REPEATS=('f16','chol16','chol_mu8','eig3_i8')
CONTROLS=('joint_shuffle','independent_shuffle','swap_numerators','swap_both')
def arch(tat,l,trial):
 if l in NEW:
  with np.load(EXTERNAL/f'{l}.npz') as raw:
   old={k:raw[k] for k in ('permutation','training','target_rows','map_F32_ratios','map_F16_ratios')}
  rows=old['target_rows'];p=old['permutation']
  base=old['map_F32_ratios'];other=old['map_F16_ratios']
  if trial>0:p=np.random.default_rng(907843+173*NEW.index(l)+trial).permutation(D)
  return tat[l+'_x'][rows],rows,old['training'],p,base,other
 with np.load(TARGET/f'{l}_tat.npz') as raw:
  rows=raw['target'];training=raw['source'];p=raw['permutation'];base=raw['map_proposed']
 return tat[LANGMAP[l]+'_x'][rows],rows,training,p,base,None
def group(l):return 'external6' if l in NEW else 'dev2' if l in DEV else 'held12'
def eigen(K):
 e,V=np.linalg.eigh(K.astype('d'))
 return e,V[:,:3].copy()
def reconstruct(K,codec,reference):
 wire=encode(K,codec)
 M=decode(wire,codec,len(K))
 eig,U=eigen(M)
 _,V=reference
 delta=(M.astype('d')-K.astype('d'))
 W=V.T@delta@V
 q1,q2,q3=U.T
 ratios=np.stack([zscore(abs(q/abs(q1).clip(min=1e-6))) for q in (q2,q3)])
 details=dict(payload=len(wire),sha=hashlib.sha256(wire).hexdigest(),
              relative=float(np.linalg.norm(delta)/np.linalg.norm(K)),
              mode_error=float(abs(W[np.tril_indices(3,-1)]).max()),
              mode_frobenius=float(np.linalg.norm(W)),min_eig=float(eig[0]))
 for j in range(3):details['cos'+str(j+1)]=float(abs(U[:,j]@V[:,j]))
 return M,ratios,details
def graph_accept(A,B,p):
 S=A@B[np.ix_(p,p)].T
 r=c.mapping(S)
 return bool(np.array_equal(r,np.arange(len(r)))),float(S.diagonal().mean())
def altered(K,H,seed):
 X=eigen(K)[1];Y=eigen(H)[1]
 r=np.random.default_rng(seed)
 same=r.permutation(D);other=r.permutation(D)
 def calc(q1,q2,q3):
  return np.stack([zscore(abs(q/abs(q1).clip(min=1.e-6))) for q in (q2,q3)])
 a=calc(*X.T);b=calc(*Y.T)
 yield 'joint_shuffle',a,calc(Y[:,0],Y[same,1],Y[same,2])
 yield 'independent_shuffle',a,calc(Y[:,0],Y[same,1],Y[other,2])
 yield 'swap_numerators',a,b[::-1]
 yield 'swap_both',a[::-1],b[::-1]
def infer(s,a,b):
 L=-8*np.sum((a[:,:,None]-b[:,None,:])**2,axis=0)
 return s.prior(L)
def source_cache(K):
 initial=eigen(K)
 return {m:reconstruct(K,m,initial) for m in FORMATS}
def evaluate_one(tat,l,trial,X,K,ids,cache):
 f=CODEC/f'{l}_{trial}.npz'
 if f.exists():return
 start=time.process_time()
 Y,rows,train,p,base,other=arch(tat,l,trial)
 assert np.array_equal(train,ids) and Y.shape==(512,D)
 H=c.corr(Y[:,p].copy())
 reference=eigen(H)
 maps={};report={};wire={}
 for method in (FORMATS if trial==0 else REPEATS):
  A,fa,ca=cache[method]
  B,fb,cb=reconstruct(H,method,reference)
  assert ca['payload']==cb['payload']==cost(method,D)
  s=Solver(A,B)
  pi=infer(s,fa,fb)
  maps[method]=pi;report[method]=graph_accept(s.A,s.B,pi)
  wire[method]=dict(source=ca,target=cb)
  if method=='f32':
   assert np.array_equal(A,K) and np.array_equal(B,H)
   for key,a,b in altered(A,B,37403+197*(DEV+HELD+list(NEW)).index(l)):
    m=infer(s,a,b)
    maps[key]=m;report[key]=graph_accept(s.A,s.B,m)
    wire[key]=wire[method]
   assert np.array_equal(maps['swap_both'],pi)
 # Reuse identifiers only here to compare with the prior study.
 if trial==0:
  assert np.array_equal(maps['f32'],base)
  if other is not None:assert np.array_equal(maps['f16'],other)
 z=dict(language=l,trial=trial,training=train,target=rows,permutation=p,metrics=json.dumps(report),transport=json.dumps(wire))
 scores={}
 for m,pi in maps.items():
  z['map_'+m]=pi.astype('int16');scores[m]=int(sum(p[pi]==np.arange(D)))
 np.savez_compressed(f,**z)
 print(l,trial,round(time.process_time()-start,1),scores,flush=True)
def aggregate_codec():
 rows=[];g=defaultdict(list);summary=[];checks=[];info=[]
 for l in list(NEW)+DEV+HELD:
  for j in range(4 if l in NEW else 1):
   f=CODEC/f'{l}_{j}.npz'
   if not f.exists():continue
   with np.load(f) as raw:z=dict(raw)
   assert int(z['trial'])==j and str(z['language'])==l
   p=z['permutation']
   if j>0:assert np.array_equal(p,np.random.default_rng(907843+173*NEW.index(l)+j).permutation(D))
   notes=json.loads(str(z['transport']));report=json.loads(str(z['metrics']))
   assert set(report)==set(notes)==set(REPEATS if j else FORMATS+CONTROLS)
   for name,(accepted,fit) in report.items():
    pi=z['map_'+name];assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(sum(p[pi]==np.arange(D)))
    ca,cb=notes[name]['source'],notes[name]['target']
    assert ca['payload']==cb['payload']
    row=dict(language=l,group=group(l),trial=j,method=name,hits=hit,channels=D,exact=int(hit==D),accepted=int(accepted),cos=fit,bytes_per_matrix=ca['payload'],bytes_for_pair=2*ca['payload'])
    rows.append(row)
    for tag in ([group(l),'all20'] if j==0 else ['fresh18']):
     g[tag,name].append(row)
    info.append(dict(language=l,group=group(l),trial=j,method=name,**{'source_'+k:v for k,v in ca.items()},**{'target_'+k:v for k,v in cb.items()}))
 for (tag,m),pool in g.items():
  count=len(pool);hits=sum(r['hits'] for r in pool);exact=sum(r['exact'] for r in pool)
  accepted=sum(r['accepted'] for r in pool);right=sum(r['accepted']*r['exact'] for r in pool)
  wrong=accepted-right;failed=count-exact
  rec=dict(group=tag,method=m,maps=count,bytes_per_matrix=pool[0]['bytes_per_matrix'],bytes_for_pair=pool[0]['bytes_for_pair'],hits=hits,channels=count*D,rate=hits/(count*D),exact=exact,accepted=accepted,accepted_correct=right,accepted_wrong=wrong,rejected_correct=exact-right,rejected_wrong=failed-wrong,wrong_maps=failed,wrong_among_accepted=wrong/accepted if accepted else '',passed_among_wrong=wrong/failed if failed else '')
  summary.append(rec)
  if tag in ('all20','external6','fresh18'):print(tag,m,hits,exact,count,accepted,wrong,flush=True)
  metrics=[r for r in info if r['method']==m and (tag=='fresh18' and r['trial']>0 or r['trial']==0 and (tag=='all20' or r['group']==tag))]
  assert len(metrics)==count
  checks.append(dict(group=tag,method=m,maps=count,**{k:np.mean([r[k] for r in metrics]) for k in metrics[0] if k.startswith(('source_','target_')) and not k.endswith('sha')}))
 dump('channel_codec_rows',rows);dump('channel_codec_summary',summary);dump('channel_codec_mechanism',info);dump('channel_codec_mean',checks)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e,np.load(TAT/'tatoeba_e5.npz') as tat:
   X=e['en_dose'];K=c.corr(X);ids=e['en_dose_ids']
   cache=source_cache(K)
   todo=[(l,0) for l in list(NEW)+DEV+HELD]+[(l,j) for j in range(1,4) for l in NEW]
   for l,j in todo:
    if flags and l not in flags:continue
    evaluate_one(tat,l,j,X,K,ids,cache)
 aggregate_codec()
