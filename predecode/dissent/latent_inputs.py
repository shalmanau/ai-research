"""Portable access to the exact shuffled E5 cosine graph pairs, no CWD assumptions."""
from pathlib import Path
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
class E5Graphs:
 def __init__(self,archive=None,official=None):
  if archive is None:archive=HERE.parent/'data/e5/massive_e5.npz'
  self.official=Path(official) if official is not None else HERE/'results/official'
  self.z=np.load(archive)
  en=self.z['en_train_ids'];add=self.z['en_extra_ids']
  ids=np.r_[en,add];Z=np.vstack((self.z['en_train'],self.z['en_extra']))
  assert len(ids)==len(set(ids))==1536+306 and Z.shape==(len(ids),384)
  self.en={int(i):x for i,x in zip(ids,Z)}
 @lru_cache(maxsize=4)
 def vectors(self,lang,r=1.):
  r=float(r); assert lang in LANGS and r in (1.,.8)
  X=self.z[lang+'_train']
  with np.load(self.official/(lang+'_'+str(r)+'.npz')) as file:
   u,v=file['training'],file['english']
  assert np.array_equal(u,self.z[lang+'_train_ids'])
  Y=np.stack([self.en[int(i)] for i in v])
  assert X.dtype==Y.dtype==np.float32 and X.shape==Y.shape==(1536,384)
  for i in range(3):
   a=slice(512*i,512*(i+1))
   assert len(set(u[a])&set(v[a]))==round(512*r)
  return X,Y,u,v
 def matrices(self,lang,i,r=1.):
  """Return raw target and English Gram matrices, then IDs for evaluation only."""
  assert i in (0,1,2)
  X,Y,u,v=self.vectors(lang,r)
  p=slice(512*i,512*(i+1))
  G=X[p]@X[p].T; H=Y[p]@Y[p].T
  return G,H,u[p],v[p]
