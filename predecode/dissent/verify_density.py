"""Recount nested same-order precision curves from stored predictions and F16 packets."""
from verify_boundary import raw_packet,load,hit,equal,ROOT,TARGET,np
from collections import defaultdict
import csv,sys
SIZES=(352,384,400,416,448,512,576,640,768,896,0)
def write(name,items):
 with (ROOT/('channel_density_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def run(replay):
 grouped=defaultdict(list);records=[];totals=[]
 K=raw_packet(load('channel_service','source')['f16'],'f16')
 for l in TARGET:
  base=load('channel_service',l+'_tat')
  prior=load('channel_codec',l+'_0')
  for size in SIZES:
   z=load('channel_density',f'{l}_{size}')
   n=size or len(base['rows']);tag=size or 'full'
   equal(base['rows'][:n],z['rows']);equal(base['permutation'],z['permutation'])
   if not size:equal(z['f16'],base['f16'])
   H=raw_packet(z['f16'],'f16')
   if replay:
    from moment_order import align
    equal(align(K,H)['order'],z['map_f16_moment3'])
   metrics={k:float(z[k]) for k in ('angle3','gap34','moment3_rms','old_ratios_rms')}
   overlap=len(set(z['rows'])&set(prior['target']))
   same_order=int(np.array_equal(z['permutation'],prior['permutation']))
   same_rows=int(np.array_equal(z['rows'],prior['target']))
   for prec in ['f32','f16']:
    for method in ['old_ratios','moment3']:
     name='map_'+prec+'_'+method;pi=z[name]
     hits=hit(z['permutation'],pi)
     if not size and name in base:equal(pi,base[name])
     if same_rows and same_order and method=='old_ratios':equal(pi,prior['map_'+prec])
     rec=dict(language=l,size=tag,n=n,precision=prec,method=method,channels=384,hits=hits,exact=int(hits==384),overlap=overlap,same_rows=same_rows,same_order=same_order,**metrics)
     grouped[tag,prec,method].append(rec);records.append(rec)
 for (tag,prec,m),pool in grouped.items():
  assert len(pool)==14
  counts={k:sum(r[k] for r in pool) for k in ['hits','exact','channels','overlap','same_rows','same_order']}
  st={'median_'+k:np.median([r[k] for r in pool]) for k in metrics}
  row=dict(size=tag,precision=prec,method=m,languages=len(pool),**counts,**st)
  totals.append(row);print(tag,prec,m,row['hits'],row['exact'],round(st['median_angle3'],4))
 assert len(records)==14*11*4 and len(totals)==44
 write('rows',records);write('summary',totals)
 print('Checked',len(records),'assignments. F16 replay:',replay)
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run('--replay' in sys.argv)
