"""Nested row-count check for F16 under a MASSIVE to Tatoeba corpus switch."""
from channel_service import packets,TAT,LANGMAP,c,OUTPUT
from channel_boundary import Solver,result,frames,save,digest,decode
import numpy as np
from pathlib import Path
import time,sys
OUT=Path('results/channel_density');OUT.mkdir(exist_ok=True,parents=True)
SIZES=(352,384,400,416,448,512,576,640,768,896,0)
def bank(wire):
 output={}
 for precision,packet in wire.items():
  M=decode(packet,precision)
  output[precision]=(M,frames(M,False)[0])
 return output
def solve_only(source,right):
 target=bank(right)
 maps={}
 for code in ('f32','f16'):
  K,f=source[code];H,g=target[code]
  Q=Solver(K,H)
  for m in ['old_ratios','moment3']:
   maps['map_'+code+'_'+m]=result(Q,f[m],g[m]).astype('int16')
 return maps,target
def angles(target):
 A,X=target['f32'];B,Y=target['f16']
 w,U=np.linalg.eigh(A.astype('d'))
 z,V=np.linalg.eigh(B.astype('d'))
 s=np.linalg.svd(U[:,:3].T@V[:,:3],compute_uv=False)
 angle=float(np.rad2deg(np.arccos(s.min().clip(0,1))))
 report=dict(gap34=w[3]-w[2],angle3=angle)
 for m in ('moment3','old_ratios'):
  report[m+'_rms']=np.sqrt(((X[m].astype('d')-Y[m].astype('d'))**2).mean())
 return report
def run():
 with np.load('../data/e5/massive_e5.npz') as e:
  source=packets(c.corr(e['en_dose']))
  with np.load(OUTPUT/'source.npz') as z:
   assert np.array_equal(e['en_dose_ids'],z['training'])
   assert source['f16']==z['f16'].tobytes() and digest(source['f32'])==z['f32_sha']
 source=bank(source)
 with np.load(TAT/'tatoeba_e5.npz') as t:
  for l,code in LANGMAP.items():
   with np.load(OUTPUT/f'{l}_tat.npz') as z:base=dict(z)
   rows=base['rows'];perm=base['permutation']
   values=t[code+'_x'][rows][:,perm].copy()
   assert len(values)==len(rows)
   for size in SIZES:
    file=OUT/f'{l}_{size}.npz'
    if file.exists():continue
    began=time.process_time()
    n=size or len(rows)
    right=packets(c.corr(values[:n]))
    maps,target=solve_only(source,right)
    report=angles(target)
    if not size:
     assert base['f16'].tobytes()==right['f16'] and digest(right['f32'])==base['f32_sha']
     for name,p in maps.items():
      if name in base:assert np.array_equal(p,base[name])
    save(file,permutation=perm,rows=rows[:n],f16=np.frombuffer(right['f16'],dtype='u1'),f32_sha=digest(right['f32']),**maps,**report)
    hits=[int((perm[p]==np.arange(384)).sum()) for p in maps.values()]
    print(l,n,hits,round(report['angle3'],4),round(time.process_time()-began,1),flush=True)
if __name__=='__main__':run()
