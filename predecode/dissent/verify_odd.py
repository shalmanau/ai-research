"""Recount pre-normalization contributions and intervention effects using only NumPy."""
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent/'results'
def write(name,items):
 with (ROOT/('channel_odd_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def ratio(a,b):return a/np.maximum(b,1e-28)
def corr(a,b):return ratio(((a-a.mean(0))*(b-b.mean(0))).mean(0),a.std(0)*b.std(0))
def run():
 static=list(csv.DictReader((ROOT/'channel_odd_static.csv').open()))
 assert len(static)==122
 primary=[r for r in static if r['label']=='reference' and int(r['layer'])==11 and int(r['gains'])==1 and float(r['alpha'])==1.]
 assert len(primary)==1
 m=primary[0]
 with np.load(ROOT/'channel_odd/basis.npz') as z:
  A=z['empirical'];U=z['static'];s=z['s']
  assert np.allclose(U.T@U,np.eye(2))
  assert np.allclose(np.array([m['s1'],m['s2']],dtype='d'),s)
  mass=.5*np.square(np.linalg.qr(A[:,:2])[0].T@U).sum()
  assert np.isclose(mass,float(m['mass']))
 print('Static mass',mass,'two singular values',s)
 for label in ('permuted','signed'):
  scores=np.array([float(r['mass']) for r in static if r['label']==label])
  assert len(scores)==32
  print(label,'mass min/median/max',np.min(scores),np.median(scores),np.max(scores))
 records=[];effects=[];power=[]
 for l in ('en','ko','ell','uniform','white'):
  with np.load(ROOT/f'channel_odd/{l}.npz') as raw:z={k:raw[k] for k in raw.files}
  assert z['error_identity']<1.e-10 and z['error_ref']<5.e-5
  idx=z['idx'];length=z['length']
  assert len(idx)==len(set(idx))==len(length)==512
  assert z['proj'].shape==(3,length.sum(),5) and z['pooled'].shape==(3,512,5)
  if l in ('en','ko','ell'):
   assert z['error_ref']>=0.
   with np.load(ROOT/f'channel_branch/{l}.npz') as b:
    assert np.array_equal(idx,b['idx']) and np.array_equal(length,b['lens'])
    assert np.allclose(b['scaled'][3,:,1:4],z['score'][0,2],atol=5.e-5)
  start=np.r_[0,np.cumsum(length)[:-1]]
  assert np.allclose(np.add.reduceat(z['proj'],start,axis=1)/length[None,:,None],z['pooled'])
  for g,kind in enumerate(('proj','pooled')):
   r,o,e=z[kind];v=r.var(0)
   stats=dict(residual=v,odd=o.var(0),even=e.var(0),after_odd=(r+o).var(0),after_both=(r+o+e).var(0),odd_fraction=ratio((r+o).var(0),v),even_fraction=ratio(e.var(0),v),final_fraction=ratio((r+o+e).var(0),v),corr_odd=corr(r,o),corr_even=corr(r,e),corr_odd_even=corr(r+o,e),corr_both=corr(r,o+e))
   white=(s*s)*(384./383.)
   for i,axis in enumerate(('q2','q3','q4','w1','w2')):
    record=dict(group=l,stage='token' if g==0 else 'sentence',axis=axis,**{k:arr[i] for k,arr in stats.items()})
    record['expected_white']=white[i-3] if l=='white' and g==0 and i>=3 else ''
    records.append(record)
   power.append(dict(group=l,stage='token' if g==0 else 'sentence',**dict(zip(('residual','odd','even'),z['power'][:,g]))))
   print(l,kind,'odd fraction',np.round(stats['odd_fraction'],6),'both',np.round(stats['final_fraction'],6))
   if l=='white' and g==0:print('Expected vs measured white projected variance',white,stats['after_odd'][3:])
  assert np.array_equal(z['scale'],np.array([0.,.9,1.,1.1,2.]))
  assert z['score'].shape==(3,5,512,3) and z['cos'].shape==(3,5,512)
  assert np.allclose(z['cos'][:,2],1.)
  assert np.allclose(z['score'][:,2],z['score'][0,2])
  orig=z['score'][0,2].var(0)
  for i,part in enumerate(('odd','even','both')):
   for j,scale in enumerate(z['scale']):
    vals=z['score'][i,j].var(0);cs=z['cos'][i,j]
    for k in range(3):
     effects.append(dict(group=l,part=part,scale=scale,axis=k+2,base=orig[k],variance=vals[k],multiple=vals[k]/orig[k],cos_mean=cs.mean(),cos_min=cs.min()))
 assert len(records)==50 and len(effects)==225 and len(power)==10
 write('raw',records);write('effects',effects);write('power',power)
 print('Checked 122 static trials, 5 × 512 samples, 75 interventions and 225 directional measurements.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
