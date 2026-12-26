"""Recount all maps in the orientation study. --replay requires only the saved packets."""
import numpy as np
from verify_spectrum import ROOT,C,table,data,equal,check
from verify_transfer import TARGET,SERVICE
from collections import defaultdict
import hashlib,json,sys
DEV=['ru','ko']
LANGS=SERVICE+DEV+[l for l in TARGET if l not in DEV]
def subgroup(l):return 'external6' if l in SERVICE else 'dev2' if l in DEV else 'held12'
def load(folder,name):return data(folder+'/'+name+'.npz')
def sha(v):return hashlib.sha256(v.tobytes()).hexdigest()
def hit(p,m):
 equal(np.sort(m),C)
 return int((m==np.argsort(p)).sum())
def old():
 z=table('reorient_rows','language','method')
 total=table('reorient_summary','group','method')
 groups=defaultdict(list)
 methods=['ritz3','moment3','project2','ritz3_raw']
 choice=json.loads((ROOT/'channel_reorient_choice.json').read_text())
 assert len(z)==140
 for l in LANGS:
  rec=load('channel_reorient',l);ref=load('channel_codec',l+'_0')
  for k in ['target','training','permutation']:equal(rec[k],ref[k])
  equal(rec['map_old_ratios'],ref['map_f16'])
  expected=json.loads(str(ref['transport']))['f16']
  assert list(rec['hashes'])==[expected[k]['sha'] for k in ['source','target']]
  for m,(ok,fit) in json.loads(str(rec['metrics'])).items():
   n=hit(rec['permutation'],rec['map_'+m])
   check(z[l,m],hits=n,channels=384,exact=int(n==384),accepted=int(ok),cos=fit)
   for label in ([subgroup(l)] if l in DEV else [subgroup(l),'other18']):groups[label,m].append((n,int(ok)))
 def score(name):
  hs=[x[0] for x in groups['dev2',name]]
  return sum(hs),min(hs)
 assert max(methods,key=score)==choice['winner']
 assert len(groups)==len(total)
 for key,pool in groups.items():
  n=len(pool);hits=sum(x for x,_ in pool);exact=sum(x==384 for x,_ in pool)
  accepted=sum(a for _,a in pool);wrong=sum(a for h,a in pool if h!=384)
  check(total[key],maps=n,hits=hits,channels=n*384,rate=hits/(384*n),exact=exact,accepted=accepted,accepted_wrong=wrong,rejected_correct=exact-accepted+wrong)
 print('Verified',len(z),'pilot orders, byte hashes and development choice.')
def raw_packet(a,codec):
 assert a.dtype==np.uint8
 assert len(a)==(295680 if codec=='f32' else 147840)
 vals=np.frombuffer(a,dtype='<f4' if codec=='f32' else '<f2')
 z=np.empty((384,384),dtype='f')
 i,j=np.tril_indices(384)
 z[i,j]=vals;z[j,i]=vals
 assert np.isfinite(z).all() and np.allclose(z.diagonal(),1.,atol=2.e-5)
 return z
def fresh(replay):
 rows=table('boundary_rows','language','cohort','method')
 sums=table('boundary_summary','cohort','group','method')
 split=table('boundary_splits','language','cohort')
 ci=table('boundary_ci','cohort','group','comparison')
 tg=defaultdict(list);count=0;recalculated=0
 src={sp:load('channel_packets','en_'+sp) for sp in ['train','validation']}
 old_src=load('channel_codec','ru_0')['training']
 assert len(set.union(set(old_src),*(set(v['rows']) for v in src.values())))==3*1536
 for j,l in enumerate(LANGS):
  earlier=load('channel_codec',l+'_0')
  equal(earlier['training'],old_src)
  packets={name:load('channel_packets',l+'_'+name) for name in ['main','strict']}
  p=np.random.default_rng(621029+53*j).permutation(384)
  for tag,rec in packets.items():
   equal(p,rec['permutation']);equal(earlier['target'],rec['old_rows'])
   assert not set(rec['rows'])&set(earlier['target']) and len(set(rec['rows']))==len(rec['rows'])
   row=split[l,tag]
   assert row['sha']==sha(rec['f16'])
   check(row,source_train=1536,source_val=1536,n=len(rec['rows']),old_source_spellings=0,old_source_ids=0,command_spelling_hits=0,old_rows=0,old_local_spellings=0,duplicate_spellings=0,adequate=int(len(rec['rows'])>=400))
   if tag=='strict':check(row,old_all_spellings=0,concurrent_spellings=0)
  for name in ['main','validation','strict','float']:
   rec=load('channel_boundary',l+'_'+name)
   direct='f32' if name=='float' else 'f16'
   A=src['validation' if name=='validation' else 'train']
   B=packets['strict' if name=='strict' else 'main']
   n=len(B['rows'])
   equal(p,rec['permutation'])
   assert str(rec['left_sha'])==sha(A[direct]) and str(rec['right_sha'])==sha(B[direct])
   info=json.loads(str(rec['metrics']))
   for m,(ok,quality) in info.items():
    count+=1
    r=rows[l,name,m]
    h=hit(p,rec['map_'+m])
    check(r,hits=h,channels=384,source_n=len(A['rows']),target_n=n,exact=int(h==384),accepted=int(ok),accepted_wrong=int(ok and h<384),cos=quality,bytes_per_matrix=len(A[direct]))
    for tag in [subgroup(l),'all','adequate' if n>=400 else 'small']:tg[name,tag,m].append((h,int(ok)))
   K=raw_packet(A[direct],direct);H=raw_packet(B[direct],direct)
   if replay:
    from moment_order import align
    result=align(K,H)
    equal(result['order'],rec['map_moment3'])
    assert result['passes_assignment']==info['moment3'][0]
    recalculated+=1
  if replay:print('Replayed',l,recalculated,flush=True)
 assert count==len(rows)==360 and len(tg)==len(sums)
 for key,pool in tg.items():
  name,tag,m=key
  n=len(pool);hits=sum(x for x,_ in pool);exact=sum(x==384 for x,_ in pool)
  accepted=sum(a for _,a in pool);wrong=sum(a for h,a in pool if h!=384)
  check(sums[key],maps=n,hits=hits,channels=n*384,rate=hits/(384*n),exact=exact,accepted=accepted,accepted_wrong=wrong,rejected_correct=exact-accepted+wrong)
  if (name,tag,m) in ci:
   diff=(np.array(tg[name,tag,'moment3'])[:,0]-np.array(pool)[:,0])/384.
   mns=np.random.default_rng(41039).choice(diff,(10000,len(diff))).mean(1)
   lo,hi=np.quantile(mns,[.025,.975])
   check(ci[key],languages=n,difference=diff.mean(),lower=lo,upper=hi)
 print('Verified',count,'fresh-split orders, all available byte hashes, row identities, acceptance counts and paired intervals.')
def rotations():
 rows=table('rotation_rows','language','method')
 sums=table('rotation_summary','group','method')
 tg=defaultdict(list);count=0
 for l in LANGS:
  r=load('channel_rotation',l);basis=load('channel_boundary',l+'_main')
  for k in ['left_sha','right_sha','permutation','target_n']:equal(r[k],basis[k])
  p=basis['permutation'];n=int(basis['target_n'])
  equal(r['map_base_moment'],basis['map_moment3']);equal(r['map_base_direct'],basis['map_old_ratios'])
  info=json.loads(str(r['metrics']))
  if n>=400:
   equal(r['map_base_rank4'],basis['map_moment4'])
   np.testing.assert_allclose(info['physical_swap34']['relative_before'],info['physical_matched4max']['relative_before'],rtol=1.e-7,atol=1.e-12)
  for m,metadata in info.items():
   count+=1;h=hit(p,r['map_'+m]);accepted=int(metadata['accepted'])
   ref='base_direct' if m.endswith('_direct') else 'base_rank4' if m.startswith('rank4_') or m=='base_rank4' else 'base_moment'
   same=int(np.array_equal(r['map_'+m],r['map_'+ref]))
   row=rows[l,m]
   assert row['accepted']==str(bool(accepted))
   check(row,hits=h,channels=384,exact=int(h==384),accepted_wrong=int(h!=384 and accepted),same_as_base=same,target_n=n,**{k:v for k,v in metadata.items() if k!='accepted'})
   if m.startswith('cross_'):
    angle=float(m.split('_')[1]);check(row,projector_delta=np.sqrt(2)*np.sin(np.deg2rad(angle)))
   if m.startswith('rank4_') or m.endswith('_moment'):
    assert float(row['descriptor_delta'])<1.e-4 and float(row['mc_max'])<1.e-4
   for tag in [subgroup(l),'all','adequate' if n>=400 else 'small']:tg[tag,m].append((h,accepted,same))
 assert count==len(rows) and len(tg)==len(sums)
 for key,pool in tg.items():
  n=len(pool);hits=sum(x for x,_,_ in pool);exact=sum(x==384 for x,_,_ in pool)
  accepted=sum(a for _,a,_ in pool);wrong=sum(a for h,a,_ in pool if h!=384)
  check(sums[key],maps=n,hits=hits,channels=n*384,rate=hits/(384*n),exact=exact,accepted=accepted,accepted_wrong=wrong,same_as_base=sum(s for _,_,s in pool))
 print('Verified',count,'orientation and boundary maps, controls and geometric checks.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 old();fresh('--replay' in sys.argv);rotations()
