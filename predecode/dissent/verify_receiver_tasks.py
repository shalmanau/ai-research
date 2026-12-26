"""Recount each original and repaired MASSIVE decision using only saved order and prediction files."""
from verify_boundary import LANGS as CAL, SERVICE, ROOT, C, hit, load, equal
from verify_spectrum import LANG,TASKS
from collections import defaultdict
import numpy as np
import csv
def write(name,items):
 with (ROOT/('channel_receiver_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def measures(x,ref,gold,keep):
 ok=x==gold;held=x==ref
 return dict(n=x.size,correct=int(ok.sum()),same=int(held.sum()),changes=int((~held).sum()),
  fresh=int(keep.sum()),fresh_correct=int(ok[keep].sum()),fresh_same=int(held[keep].sum()))
def scores(d):
 return dict(accuracy=d['correct']/d['n'],agreement=d['same']/d['n'],
             fresh_accuracy=d['fresh_correct']/d['fresh'],fresh_agreement=d['fresh_same']/d['fresh'])
def run():
 stats=[];detail=[];summary=[];g=defaultdict(list)
 teacher=[load('channels',t+'_full') for t in LANG]
 source=load('channel_packets','en_train')['rows']
 gold=np.stack([r['gold'] for r in teacher])
 reference=np.stack([r['original'] for r in teacher])
 raw=None
 for l in CAL:
  r=load('channel_receiver_tasks',l)
  b=load('channel_packets',l+'_main');w=load('channel_boundary',l+'_main')
  f=load('channel_boundary',l+'_float');ctl=load('channel_mapbasis',l)
  p=b['permutation'];equal(p,r['permutation']);equal(r['languages'],LANG)
  for z in [w,f,ctl]:equal(p,z['permutation'])
  equal(r['source'],source);equal(b['rows'],r['target_rows'])
  for item in teacher:equal(item['test'],r['test']);equal(item['training'],r['training'])
  assert len(set(source)|set(r['training'])|set(r['test']))==2*1536+2974
  equal(r['gold'],gold);equal(r['pred_original'],reference)
  if raw is None:raw=r['raw_sha']
  equal(raw,r['raw_sha'])
  assert all(r['obs_sha']!=raw)
  keep=r['fresh'];n=len(b['rows']);good=n>=400;ext=l in SERVICE
  assert keep.shape==(16,2974) and keep.dtype==bool
  pairs=dict(original=np.argsort(p),broken=C,old_ratios=w['map_old_ratios'],old_pair=w['map_old_pair'],
             moment3=w['map_moment3'],map_plane=ctl['map_map_plane'],full_ratios=f['map_old_ratios'])
  for m,q in pairs.items():
   equal(r['map_'+m],q)
   predicted=r['pred_'+m]
   hits=hit(p,q)
   if hits==384:equal(predicted,reference)
   assert predicted.shape==gold.shape==(16,2,2974)
   for i,t in enumerate(TASKS):
    values=measures(predicted[:,i],reference[:,i],gold[:,i],keep)
    fields=dict(calibration=l,rows=n,method=m,task=t,hits=hits)
    stats.append(dict(**fields,**values,**scores(values)))
    for k,target in enumerate(LANG):
     v=measures(predicted[k,i],reference[k,i],gold[k,i],keep[k])
     detail.append(dict(**fields,language=target,**v,**scores(v)))
     groups=['all','external6' if ext else 'shared14','same_language' if l==target else 'cross_language']
     if good:
      groups.append('adequate')
      if ext:groups.append('external5')
     for a in groups:g[a,m,t].append((l,hits,v))
 for (a,m,t),cases in g.items():
  values={k:sum(r[k] for _,_,r in cases) for k in cases[0][2]}
  maps={l:h for l,h,_ in cases}
  summary.append(dict(group=a,method=m,task=t,maps=len(maps),pairs=len(cases),positions=sum(maps.values()),
   channels=384*len(maps),exact=sum(h==384 for h in maps.values()),**values,**scores(values)))
  if a in ['all','adequate','external5']:print(a,m,t,values['n'],values['changes'],round(summary[-1]['accuracy']*100,3),round(summary[-1]['agreement']*100,3))
 assert len(stats)==280 and len(detail)==4480 and len(summary)==98
 assert all(r['pairs']==(14 if r['group']=='same_language' else 306) for r in summary if r['group'].endswith('_language'))
 write('services',stats);write('cases',detail);write('tasks',summary)
 print('Checked',sum(r['n'] for r in detail),'decisions including references and repeats.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
