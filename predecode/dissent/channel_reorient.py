"""Repair orientations using already rounded F16 correlation matrices."""
from channel_codec import arch,graph_accept,group,NEW,CODEC,infer
from channel_shift import TAT,DEV,HELD,c,D,Solver,zscore,dump
from channel_wire import encode,decode
import numpy as np
from pathlib import Path
from collections import defaultdict
import hashlib,json,time,sys
OUT=Path('results/channel_reorient');OUT.mkdir(exist_ok=True,parents=True)
CANDIDATES=('ritz3','moment3','project2','ritz3_raw')
CONTROLS=('old_ratios','old_pair','uniform_only')
def orient(K,U,r,kind):
 # U spans the weakest r-dimensional subspace. The remaining columns of
 # V form any orthonormal basis of the complement of the one-vector score.
 v=U[:,:r].sum(0)
 v/=np.linalg.norm(v)
 Q=np.linalg.qr(v[:,None],mode='complete')[0]
 V=U[:,:r]@Q
 if V[:,0].sum()<0:V[:,0]*=-1
 X=V[:,1:]
 if kind=='ritz':op=X.T@K@X
 elif kind=='moment':op=(X.T*(X**2).sum(1))@X
 else:raise ValueError(kind)
 R=np.linalg.eigh((op+op.T)/2)[1]
 V[:,1:]=X@R
 if r==2:V=np.column_stack([V,U[:,2]])
 return V
def features(V,method):
 q1,q2,q3=V.T
 if method in ('old_pair','ritz3_raw'):return abs(V[:,1:3].T)
 if method=='uniform_only':return abs(q1)[None,:]
 return abs(V[:,1:3].T/abs(q1).clip(min=1e-6)[None,:])
def descriptors(K):
 A=K.astype('d')
 U=np.linalg.eigh(A)[1][:,:3]
 rt=orient(A,U,3,'ritz')
 axes=dict(old_ratios=U,old_pair=U,uniform_only=rt,ritz3=rt,moment3=orient(A,U,3,'moment'),
           project2=orient(A,U,2,'ritz'),ritz3_raw=rt)
 # Equivariance checks in the weak subspace. Keep q3 fixed for project2.
 rng=np.random.default_rng(905183)
 verification={}
 for name in CANDIDATES:
  r=2 if name=='project2' else 3
  basis=U.copy()
  basis[:,:r]=basis[:,:r]@np.linalg.qr(rng.standard_normal((r,r)))[0]
  new=orient(A,basis,r,'moment' if name=='moment3' else 'ritz')
  a,b=features(axes[name],name),features(new,name)
  err=float(np.max(abs(a-b)/np.maximum(1,abs(a))))
  assert err<1.e-6,(name,err)
  verification[name]=err
 f={}
 for name,V in axes.items():f[name]=np.stack([zscore(x) for x in features(V,name)])
 return f,axes,verification
def solve_only(left,right):
 # Matching access is limited to these two byte strings, with known d and codec.
 K,H=(decode(x,'f16',384) for x in [left,right])
 f,a,va=descriptors(K);g,b,vb=descriptors(H)
 s=Solver(K,H)
 maps={k:infer(s,f[k],g[k]) for k in CANDIDATES+CONTROLS}
 quality={k:graph_accept(s.A,s.B,v) for k,v in maps.items()}
 return maps,quality,a,b,va,vb
def diagnose(K,axes):
 U=np.linalg.eigh(K.astype('d'))[1][:,:3]
 out={}
 for name,V in axes.items():
  R=U.T@V
  out[name]=dict(cos1=float(abs(R[0,0])),cos2=float(abs(R[1,1])),cos3=float(abs(R[2,2])),
                 min_space_cos=float(np.linalg.svd(R,compute_uv=False).min()),
                 min_q1=float(np.min(V[:,0]*np.sign(V[:,0].sum()))))
 return out
def one(K,ids,tat,l):
 file=OUT/(l+'.npz')
 if file.exists():return
 start=time.process_time()
 Y,rows,train,p,_,_=arch(tat,l,0)
 H=c.corr(Y[:,p].copy())
 assert len(rows)==512 and np.array_equal(train,ids)
 left,right=encode(K,'f16'),encode(H,'f16')
 hashes=[hashlib.sha256(x).hexdigest() for x in (left,right)]
 maps,metrics,a,b,va,vb=solve_only(left,right)
 # No ground truth has gone into solve_only. All comparison follows.
 with np.load(CODEC/(l+'_0.npz')) as ref:
  assert np.array_equal(ref['permutation'],p)
  assert np.array_equal(ref['map_f16'],maps['old_ratios'])
  traces=json.loads(str(ref['transport']))['f16']
  assert hashes==[traces[side]['sha'] for side in ['source','target']]
 if l in NEW:
  with np.load('results/channel_external/'+l+'.npz') as raw:assert np.array_equal(raw['map_F16_raw_pair'],maps['old_pair'])
 else:
  with np.load('results/channel_parts/'+l+'.npz') as raw:assert np.array_equal(raw['map_F16_abs_raw_8'],maps['old_pair'])
 shape={'source':diagnose(K,a),'target':diagnose(H,b)}
 verification={m:max(va[m],vb[m]) for m in va}
 body=dict(permutation=p,training=train,target=rows,hashes=np.asarray(hashes),metrics=json.dumps(metrics),shape=json.dumps(shape),rotation_check=json.dumps(verification))
 for m,pi in maps.items():body['map_'+m]=pi.astype('int16')
 np.savez_compressed(file,**body)
 print(l,round(time.process_time()-start,1),{m:int(sum(p[pi]==np.arange(D))) for m,pi in maps.items()},flush=True)
def score(p,pi):return int(np.sum(p[pi]==np.arange(D)))
def select():
 stats=defaultdict(list)
 for lang in DEV:
  with np.load(OUT/(lang+'.npz')) as z:
   for m in CANDIDATES+CONTROLS:stats[m].append(score(z['permutation'],z['map_'+m]))
 winner=max(CANDIDATES,key=lambda m:(sum(stats[m]),min(stats[m])))
 assert sum(stats['old_ratios'])==384 and sum(stats['old_pair'])==395
 choice=dict(dev=DEV,scores=dict(stats),winner=winner,viable=sum(stats[winner])>395)
 Path('results/channel_reorient_choice.json').write_text(json.dumps(choice,indent=2)+'\n')
 print('Selection',choice,flush=True)
 return choice
def aggregate(choice):
 rows=[];g=defaultdict(list)
 for l in DEV+((HELD+list(NEW)) if choice['viable'] else []):
  f=OUT/(l+'.npz')
  if not f.exists():continue
  with np.load(f) as raw:z=dict(raw)
  metrics=json.loads(str(z['metrics']));shape=json.loads(str(z['shape']))
  control=json.loads(str(z['rotation_check']))
  assert max(control.values())<1.e-6
  for m in CANDIDATES+CONTROLS:
   p=z['permutation'];pi=z['map_'+m]
   assert np.array_equal(np.sort(pi),np.arange(D))
   hit=score(p,pi)
   accepted=int(metrics[m][0]);exact=int(hit==384)
   vals={side+'_'+key:x for side in shape for key,x in shape[side][m].items()}
   row=dict(language=l,group=group(l),method=m,selected=int(choice['winner']==m),hits=hit,channels=D,exact=exact,accepted=accepted,cos=metrics[m][1],max_orientation_change=control.get(m,''),**vals)
   rows.append(row)
   for label in ([group(l)] if l in DEV else [group(l),'other18']):g[label,m].append(row)
 summary=[]
 for (tag,m),pool in g.items():
  hits=sum(v['hits'] for v in pool)
  exact=sum(v['exact'] for v in pool)
  accepted=sum(v['accepted'] for v in pool)
  wrong=sum(v['accepted']*(1-v['exact']) for v in pool)
  rec=dict(group=tag,method=m,selected=int(choice['winner']==m),maps=len(pool),hits=hits,channels=len(pool)*384,rate=hits/(384*len(pool)),exact=exact,accepted=accepted,accepted_wrong=wrong,rejected_correct=exact-accepted+wrong)
  rec.update({k:np.mean([r[k] for r in pool]) for k in pool[0] if k.startswith(('source_','target_'))})
  summary.append(rec)
  print(tag,m,hits,exact,accepted,wrong,flush=True)
 dump('channel_reorient_rows',rows);dump('channel_reorient_summary',summary)
if __name__=='__main__':
 with np.load('../data/e5/massive_e5.npz') as raw,np.load(TAT/'tatoeba_e5.npz') as tat:
  K=c.corr(raw['en_dose']);ids=raw['en_dose_ids']
  for lang in DEV:one(K,ids,tat,lang)
  choice=select()
  if choice['viable'] and 'dev' not in sys.argv[1:]:
   for lang in HELD+list(NEW):one(K,ids,tat,lang)
 aggregate(choice)
