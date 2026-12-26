"""Recount relative signs, joint assignments and the single-polarity-bit control."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import hashlib,csv,sys
ROOT=Path(__file__).resolve().parent/'results'
OUT=ROOT/'channel_polarity'
D=384
LIST=sorted(x.stem.removesuffix('_main') for x in (ROOT/'channel_packets').glob('*_main.npz'))
FLO=sorted(x.stem for x in (ROOT/'channel_flores_packets').glob('*.npz'))
def load(path):
 with np.load(path) as a:return dict(a)
def write(name,items):
 with (ROOT/f'channel_polarity_{name}.csv').open('w') as stream:
  head=list(dict.fromkeys(k for row in items for k in row))
  w=csv.DictWriter(stream,fieldnames=head);w.writeheader();w.writerows(items)
def get(a,path):
 tag=str(a['source']);kind=str(a['kind']);n=int(a['n'])
 if kind in ('main','float','density'):
  seed=734635+79*LIST.index(tag)
  z=load(ROOT/'channel_density'/path.name.removeprefix('density_')) if kind=='density' else load(ROOT/'channel_packets'/(tag+'_main.npz'))
  assert len(z['rows'])==n
  assert np.array_equal(a['permutation'],z['permutation'])
  k='f32' if kind=='float' else 'f16'
  if kind=='density':group=kind+'_'+(str(n) if n<=896 else 'full')
  else:group=kind+('_19' if n>=400 else '_thai')
  return seed,z[k],group
 if kind=='encoder':
  assert n==1536 and np.array_equal(a['permutation'],np.random.default_rng(751143).permutation(D))
  return 751144,a['f16'],kind+'_'+str(a['readout'])
 assert kind=='flores' and len(FLO)==12
 key=path.stem.split('_')[-1];i=('dev','devtest','both').index(key)
 z=load(ROOT/f'channel_flores_packets/{tag}.npz')
 assert np.array_equal(z['permutation_'+key],a['permutation'])
 assert n==[512,512,1024][i]
 return 784221+41*FLO.index(tag)+i,z['f16_'+key],kind+'_'+str(n)
def packet(buf):
 i,j=np.tril_indices(D)
 x=np.empty((D,D),'f')
 y=np.frombuffer(buf,dtype='<f2' if len(buf)==147840 else '<f4')
 x[i,j]=x[j,i]=y
 return x
def count(pre,truth,correct):
 vals=(pre==truth)
 agree=int((correct&vals).sum())
 return max(agree,int(correct.sum())-agree),int((correct&(pre*truth[0]==truth)).sum())
def run(replay):
 records=[];groups=defaultdict(list);counts=defaultdict(int)
 if replay:
  from moment_order import align
  K=packet(load(ROOT/'channel_synthetic/uniform12.npz')['f16'])
 for path in sorted(OUT.glob('*.npz')):
  a=load(path)
  seed,buf,group=get(a,path)
  assert int(a['seed'])==seed and str(a['sha'])==hashlib.sha256(buf).hexdigest()
  kind=str(a['kind']);tag=str(a['source']);n=int(a['n'])
  counts[kind]+=1
  true=np.random.default_rng(seed).choice([-1,1],size=D).astype('int8')
  H=packet(buf);target=true[:,None]*H*true[None,:]
  v,U=np.linalg.eigh(target.astype('d'))
  assert np.isclose(v[3]-v[2],a['gap34'],atol=1.e-10)
  U=U[:,:3]
  p=a['permutation'];index=np.arange(D)
  assert np.array_equal(np.sort(p),index)
  def obj(s):return float((U.T @ s)@(U.T @ s))
  assert np.isclose(obj(a['runner'])+a['gap'],obj(a['l1']),atol=1.e-9)
  assert a['runner'][0]==1 and not np.array_equal(a['runner'],a['l1'])
  assert float(a['minimum'])>1.e-14 and float(a['pair_minimum'])>1.e-14
  assert np.isclose(a['operator_radius'],a['gap']/(2*D),atol=1.e-10)
  single_flip_gap=4*(a['l1']*(U@(U.T@a['l1']))-(U*U).sum(1)).min()
  assert -1.e-8<=float(a['gap'])<=single_flip_gap+1.e-7
  if kind=='main':
   old=load(ROOT/f'channel_synthetic_transfer/{tag}_main.npz')
   assert np.array_equal(old['map_uniform12'],a['order_clean'])
  for method in (['first','local','l1','clean','random','eig'] if kind=='main' else ['first','local','l1']):
   z=a[method] if method!='clean' else true*true[0]
   assert np.all(abs(z)==1) and z[0]==1
   r=dict(kind=kind,group=group,language=tag,n=n,method=method,channels=D,gap=float(a['gap']),operator_radius=float(a['operator_radius']),cell_min=float(a['minimum']))
   if method in ['first','local','l1']:
    metric=obj(z);assert metric<=a['objective']+1.e-8
    assert np.isclose(metric,a['objective'] if method=='l1' else a[method+'_value'])
    r['objective']=metric
    if method=='first':
     assert np.array_equal(z,np.where(U[:,0]*U[0,0]<0,-1,1))
   correct=np.ones(D,'?')
   if method!='clean':
    sign,one=count(z,true,correct)
    r.update(relative=sign,all_relative=int(sign==D),one_bit=one,all_one_bit=int(one==D))
   if kind=='encoder':
    assert np.all(np.diag(H)==1) and a['min_length']>0
    for key in ('min_length','clipped','changed'):
     r[key]=float(a[key]) if key=='min_length' else int(a[key])
    gam=a['gamma_sign'][p]
    r['negative_gain']=int((gam<0).sum())
    r['gamma_relative']=count(z,true*gam,correct)[0]
   if 'order_'+method in a:
    pi=a['order_'+method]
    assert np.array_equal(np.sort(pi),index)
    if replay and method in ('first','l1'):
     direct=align(K,target*z[:,None]*z[None,:])
     assert np.array_equal(direct['order'],pi) and direct['passes_assignment']==a['accepted_'+method]
    correct=np.zeros(D,'?');correct[pi[p[pi]==index]]=True
    joint,both=count(z,true,correct)
    r.update(order=int(correct.sum()),all_order=int(correct.all()),joint=joint,all_joint=int(joint==D),joint_bit=both,all_bit=int(both==D))
    if 'accepted_'+method in a:
     accepted=int(a['accepted_'+method])
     r.update(accepted=accepted,false_accepted=int(accepted and joint<D))
   records.append(r);groups[group,method].append(r)
 assert counts['main']==counts['float']==20 and counts['density']==154 and counts['encoder']==14
 assert counts.get('flores',0) in (0,36)
 summary=[]
 for (g,m),items in groups.items():
  values={k:sum(r[k] for r in items) for k in items[0] if k in ('channels','relative','all_relative','one_bit','all_one_bit','gamma_relative','order','all_order','joint','all_joint','joint_bit','all_bit','accepted','false_accepted')}
  row=dict(group=g,method=m,sets=len(items),**values,minimum_margin=min(r['operator_radius'] for r in items),min_cell=min(r['cell_min'] for r in items))
  summary.append(row);print(g,m,values.get('relative'),values.get('all_relative'),values.get('joint'))
 write('rows',records);write('summary',summary)
 print('Checked',dict(counts),len(records),'rows and F16 replays:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
