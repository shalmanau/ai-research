"""Recount static, random-source and hybrid assignments, optional packet-only replay."""
from pathlib import Path
import numpy as np
import csv,sys
ROOT=Path(__file__).resolve().parent/'results'
def packet(raw):
 z=np.frombuffer(raw,'<f2').astype('f')
 assert len(z)==384*385//2
 i,j=np.tril_indices(384);K=np.empty((384,384),'f');K[i,j]=K[j,i]=z
 return K
def direction(U):
 Q,R=np.linalg.qr(U)
 a=Q.T@np.ones(len(Q))
 C=np.linalg.qr(a[:,None],mode='complete')[0]
 center=Q@C[:,:1]
 Z=Q@C[:,1:]
 mu,V=np.linalg.eigh((Z.T*(Z*Z).sum(1))@Z)
 x=np.abs((Z@V)/np.maximum(abs(center),1e-6)).T
 return ((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1.e-8)).clip(-4,4).astype('f')
def basis(K):return np.linalg.eigh(K.astype('d'))[1][:,:3]
def solve(K,H,x,y):
 import covariance as c
 a=list(c.channels(K))[1];b=list(c.channels(H))[1]
 A=c.standardize(a);B=c.standardize(b)
 v=c.seeds([a],[b])[0]
 L=-8*np.sum((x[:,:,None]-y[:,None,:])**2,axis=0)
 P=c.sink(v+L)
 for i in range(20):
  z=c.normscore(A@P@B.T)
  P=c.sink((z+.42*v)*min(4,2+i*.5)+L)
 return c.mapping(P)
def run(replay):
 rows=list(csv.DictReader((ROOT/'channel_odd_packet_rows.csv').open()))
 assert len(rows)==len({(r['language'],r['method']) for r in rows})==20*7
 static=packet((ROOT/'channel_odd_packet/static.bin').read_bytes())
 with np.load(ROOT/'channel_synthetic/uniform12.npz') as z:U=packet(z['f16'].tobytes())
 with np.load(ROOT/'channel_odd/basis.npz') as z:V=z['static']
 Q=basis(U)
 w=Q@Q.sum(0)
 features=direction(w[:,None]*np.column_stack((np.ones(384),V)))
 for l in dict.fromkeys(r['language'] for r in rows):
  with np.load(ROOT/f'channel_packets/{l}_main.npz') as z:
   p=z['permutation']
   H=packet(z['f16'].tobytes())
  with np.load(ROOT/f'channel_odd_packet/{l}.npz') as raw:maps=dict(raw)
  assert np.array_equal(p,maps['permutation'])
  for r in (v for v in rows if v['language']==l):
   q=maps[r['method']]
   assert np.array_equal(np.sort(q),np.arange(384))
   hits=int((p[q]==np.arange(384)).sum())
   assert hits==int(r['hits']) and int(hits==384)==int(r['perfect'])
   assert int(hits<384 and int(r['accepted']))==int(r['false_accept'])
  if replay:
   y=direction(basis(H))
   for name,K,x in [('static',static,direction(basis(static))),('hybrid_scale',U,features)]:
    guess=solve(K,H,x,y)
    assert np.array_equal(guess,maps[name]),(l,name,(guess==maps[name]).sum())
 group=[r for r in rows if r['language'] not in ('ko','ru','tha')]
 assert len(group)==7*17
 for m in dict.fromkeys(r['method'] for r in group):
  print(m,{k:sum(int(r[k]) for r in group if r['method']==m) for k in ('hits','perfect','accepted','false_accept')})
 print('Recounted 140 assignments. Replay static and hybrid_scale:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
