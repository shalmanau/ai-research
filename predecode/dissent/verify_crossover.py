"""Recompute all channel assignments from the archived F16 packets."""
from pathlib import Path
import numpy as np
from verify_odd_packet import packet,direction,basis,solve
import csv,sys
OUT=Path('results/compact_crossover')
T=Path('results/compact_restore')
S=Path('results/channel_synthetic')
SEEDS=(122317,122318,122319)
ALL=('full','skip','project','teacher','teacher_project','teacher_random','random_skip','optimized','rank3','rank4','full_project','full_random')
GROUPS={'native':('full',),'predicted':('project','teacher_project','optimized','full_project'),'random':('random_skip','teacher_random','full_random'),'none':('skip','teacher','rank3','rank4')}
def group(e):return next(k for k,entries in GROUPS.items() if e in entries)
def load(p):
 with np.load(p) as z:return dict(z)
def write(key,rows):
 with (OUT.parent/f'compact_crossover_{key}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def run(replay):
 target=load(T/'calibration.npz');rows=[]
 for seed in SEEDS:
  src=load(OUT/f'source_{seed}.npz');j=seed-SEEDS[0]
  prior=load(S/('uniform12.npz' if not j else f'repeat{j}.npz'))
  assert np.array_equal(prior['f16'],src['full']) and seed==src['seed']==prior['seed']
  for s in ALL:
   K=packet(src[s].tobytes());dx=direction(basis(K))
   z=load(OUT/f'order_{seed}_{s}.npz')
   assert len(z)==(30 if j==0 else 2)
   for t in ALL:
    for block in (0,1,2,3):
     if j and not (s==t and block==3):continue
     if block<3 and s!=t:continue
     key=f'{t}_{block}'
     order=z[key];ok=int(z[key+'_accepted'])
     p=target[f'p{block}']
     assert np.array_equal(p,np.random.default_rng(847103+37*block).permutation(384))
     assert np.array_equal(np.sort(order),np.arange(384))
     if s=='full' and j==0:
      previous=load(T/f'map_{t}.npz')
      assert np.array_equal(order,previous[f'order_{block}'])
      assert ok==int(previous[f'accepted_{block}'])
     if replay:
      H=packet(target[f'{t}_f16_{block}'].tobytes())
      assert np.array_equal(order,solve(K,H,dx,direction(basis(H))))
     n=int((p[order]==np.arange(384)).sum())
     rows.append(dict(seed=seed,source=s,target=t,source_group=group(s),target_group=group(t),block=block,
                      hits=n,perfect=int(n==384),accepted=ok,false_accept=int(ok and n<384)))
   print('verified',seed,s,flush=True)
 assert len(rows)==len(set((q['seed'],q['source'],q['target'],q['block']) for q in rows))==204
 write('maps',rows)
 grouped=[]
 for s in GROUPS:
  for t in GROUPS:
   sub=[q for q in rows if q['seed']==SEEDS[0] and q['block']==3 and q['source_group']==s and q['target_group']==t]
   grouped.append(dict(source=s,target=t,maps=len(sub),channels=384*len(sub),**{field:sum(q[field] for q in sub) for field in ('hits','perfect','accepted','false_accept')}))
 assert sum(q['maps'] for q in grouped)==144
 write('groups',grouped)
 print('Checked 144 fixed architecture combinations, 36 smaller diagonal trials and 24 alternative seeds. Replay',replay)
if __name__=='__main__':run('--replay' in sys.argv)
