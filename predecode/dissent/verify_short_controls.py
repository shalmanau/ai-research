"""Validate the exact allocation, shared controls and aggregate all short prefixes."""
from verify_odd_packet import ROOT,packet,direction,basis,solve,np
from collections import defaultdict
from pathlib import Path
import csv,sys
OUT=ROOT/'channel_short_controls'
def load(p):
 with np.load(p) as z:return dict(z)
def write(name,items):
 with (ROOT/f'channel_short_controls_{name}.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(replay):
 src=load(OUT/'sources.npz')
 assert np.array_equal(src['shuffle'],np.random.default_rng(651909).permutation(384))
 assert src['prior'].shape==(2,384)
 for n in (256,384):assert np.array_equal(src['0_'+str(n)],load(ROOT/'channel_odd_short/source.npz')[str(n)])
 rows=[];grouped=defaultdict(list);count=0
 langs=sorted(p.stem.removesuffix('_main') for p in (ROOT/'channel_packets').glob('*_main.npz') if p.stem not in ('ko_main','ru_main','tha_main'))
 assert len(langs)==17
 for l in langs:
  old=load(ROOT/f'channel_packets/{l}_main.npz')
  p=old['permutation'];same=None
  if replay:
   H=packet(old['f16'].tobytes());y=direction(basis(H))
  for trial in range(3):
   for n in (256,384):
    tag=f'{trial}_{n}';z=load(OUT/f'{l}_{tag}.npz')
    assert np.array_equal(z['permutation'],p)
    if same is None:same=z['cost']
    assert np.array_equal(z['cost'],same)
    if not trial:
     short=load(ROOT/f'channel_odd_short/{l}_{n}.npz')
     for m in ['static','empirical']:
      assert np.array_equal(short[m],z[m]) and z[m+'_ok']==short[m+'_accepted']
    elif replay:
     M=packet(src[tag].tobytes())
     assert np.array_equal(solve(M,H,src['prior'],y),z['static'])
     count+=1
    for m in ['graph','shuffled','cost','initial','empirical','static']:
     q=z[m];ok=int(z[m+'_ok']);assert np.array_equal(np.sort(q),np.arange(384))
     hits=int((p[q]==np.arange(384)).sum())
     item=dict(language=l,seed=122317+trial,n=n,method=m,hits=hits,channels=384,perfect=int(hits==384),accepted=ok,false_accept=int(ok and hits<384))
     rows.append(item);grouped[trial,n,m].append(item)
  print('Checked',l,flush=True)
 assert len(rows)==612
 summary=[]
 for (trial,n,m),items in sorted(grouped.items()):
  assert len(items)==17
  r=dict(seed=122317+trial,n=n,method=m,**{k:sum(z[k] for z in items) for k in ('hits','channels','perfect','accepted','false_accept')})
  summary.append(r);print(r)
 write('rows',rows);write('summary',summary)
 print('Checked 612 maps. Extra static replays:',count)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
