"""Recount static candidate selection and rerun the chosen prior from F16."""
from verify_odd_packet import ROOT,packet,direction,basis,solve,np
from pathlib import Path
import csv,json,sys
OUT=ROOT/'channel_weightgraph'
def load(p):
 with np.load(p) as z:return dict(z)
def run(replay):
 src=load(OUT/'sources.npz')
 entries=list(csv.DictReader((ROOT/'channel_weightgraph_rows.csv').open()))
 assert len(src)==19
 methods=[f+'_'+str(d) for f in ('odd','ffn','gaussian') for d in [1,2,4,8,12,'mix']]
 assert set(methods)|{'prior'}==set(src)
 dev=[r for r in entries if r['group']=='dev']
 assert len(dev)==40
 score=lambda m:sum(int(r['hits']) for r in dev if r['method']==m)
 best=max(methods,key=score)
 choice=json.loads((OUT/'selection.json').read_text())
 assert choice==dict(method=best,hits=score(best),branch=score('branch'),passed=(score(best)>=154 and score(best)>score('branch')))
 assert len(entries)==40+int(choice['passed'])*18*4
 K=packet(src[best].tobytes());cnt=0
 seen=set();totals={}
 for r in entries:
  m,g,l=r['method'],r['group'],r['language']
  assert (m,g,l) not in seen;seen.add((m,g,l))
  part=load(OUT/f'{g}_{l}.npz');orig=load(ROOT/f'channel_packets/{l}_main.npz')
  assert np.array_equal(part['permutation'],orig['permutation'])
  p=part['permutation'];q=part[m]
  assert np.array_equal(np.sort(q),np.arange(384))
  n=int((p[q]==np.arange(384)).sum())
  assert n==int(r['hits']) and int(r['perfect'])==(n==384)
  if m in ('branch','uniform12'):
   old=load(ROOT/f'channel_odd_packet/{l}.npz')
   assert np.array_equal(q,old['proxy' if m=='branch' else 'hybrid_graph'])
  if replay and m==best:
   H=packet(orig['f16'].tobytes())
   assert np.array_equal(q,solve(K,H,src['prior'],direction(basis(H))))
   cnt+=1
  totals[g,m]=totals.get((g,m),0)+n
 print('Checked',len(entries),'scores and',cnt,'replays.',choice,totals)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
