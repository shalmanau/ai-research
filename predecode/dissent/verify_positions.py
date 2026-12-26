"""Recount synthetic positional controls using saved lower triangles, no model required."""
from verify_boundary import LANGS as CAL,hit,raw_packet,sha,load,equal,ROOT
from verify_synthetic import groups
from collections import defaultdict
import csv,json,sys
import numpy as np
from moment_order import orient,relative_features
MODES=('uniform12','normal12','normal_pt','normal_p','normal_t','word','repeated_pt','cov_pt')
def write(name,items):
 with (ROOT/('channel_positions_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def features(M):
 w,V=np.linalg.eigh(M.astype('d'))
 U=V[:,:3]
 X,g=orient(U)
 return U,relative_features(X).astype('d'),float(w[3]-w[2])
def run(replay):
 rows=[];summary=[];g=defaultdict(list)
 states={}
 for mode in MODES:
  original=mode in MODES[:2]
  source=load('channel_synthetic' if original else 'channel_positions',mode)
  assert int(source['seed'])==122317 and int(source['n'])==1536
  if not original:assert int(source['words'])==int(not mode.startswith('normal'))
  K=raw_packet(source['f16'],'f16')
  states[mode]=features(K)
  for l in CAL:
   bank=load('channel_packets',l+'_main')
   n=len(bank['rows']);p=bank['permutation']
   if original:
    data=load('channel_synthetic_transfer',l+'_main')
    q=data['map_'+mode];ok,fit=json.loads(str(data['diagnostics']))[mode]
   else:
    data=load('channel_positions',mode+'_'+l)
    q=data['pi'];ok=bool(data['accepted']);fit=float(data['fit'])
   equal(data['permutation'],p)
   if replay:
    from moment_order import align
    trial=align(K,raw_packet(bank['f16'],'f16'))
    equal(trial['order'],q);assert trial['passes_assignment']==ok
   pos=hit(p,q)
   rec=dict(mode=mode,language=l,n=n,hits=pos,slots=384,perfect=int(pos==384),accepted=int(ok),false_accept=int(ok and pos!=384),fit=fit)
   rows.append(rec)
   for a in groups(l,n):g[a,mode].append(rec)
 U,X,_=states['uniform12']
 for (a,m),pool in g.items():
  values={k:sum(r[k] for r in pool) for k in ('hits','slots','perfect','accepted','false_accept')}
  V,Y,gap=states[m]
  angle=float(np.rad2deg(np.arccos(np.linalg.svd(U.T@V,compute_uv=False).min().clip(0,1))))
  rms=float(np.sqrt(((X-Y)**2).mean()))
  rec=dict(group=a,method=m,runs=len(pool),**values,rate=values['hits']/values['slots'],angle3=angle,rms=rms,gap34=gap)
  summary.append(rec)
  if a=='transfer':print(m,values,'angle',round(angle,4),'RMS',round(rms,4),flush=True)
 assert len(rows)==8*20 and len(summary)==8*6
 write('maps',rows);write('summary',summary)
 print('Checked',len(rows),'maps. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
