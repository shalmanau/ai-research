"""Recount MAP-derived and uncentered fourth-moment controls on saved orders."""
from verify_boundary import check,table,load,hit,equal,subgroup,LANGS,np,json,defaultdict

def prior_controls():
 rows=table('mapbasis_rows','language','method')
 sums=table('mapbasis_summary','group','method')
 tg=defaultdict(list)
 methods={'map0','map1','map1_ratios','map_plane','uncentered4'}
 for j,l in enumerate(LANGS):
  base=load('channel_boundary',l+'_main')
  r=load('channel_mapbasis',l)
  for k in ['left_sha','right_sha','permutation']:equal(r[k],base[k])
  p=base['permutation'];n=int(base['target_n'])
  assert n==int(r['n']) and int(r['seed'])==1390547+j
  gap=float(r['min_norm']);err=float(r['rotation_drift'])
  assert gap>1.e-10 and err<1.e-4
  info=json.loads(str(r['metrics']))
  assert set(info)==methods
  for m,(ok,fit) in info.items():
   h=hit(p,r['map_'+m]);accepted=int(ok)
   check(rows[l,m],hits=h,channels=384,exact=int(h==384),accepted=accepted,accepted_wrong=int(h!=384 and accepted),n=n,cos=fit,min_norm=gap,drift=err)
   for tag in [subgroup(l),'all','adequate' if n>=400 else 'small']:tg[tag,m].append((h,accepted))
 assert len(rows)==len(methods)*len(LANGS) and len(tg)==len(sums)
 for key,pool in tg.items():
  n=len(pool);hits=sum(x for x,_ in pool);exact=sum(x==384 for x,_ in pool)
  accepted=sum(a for _,a in pool);wrong=sum(a for h,a in pool if h!=384)
  check(sums[key],maps=n,hits=hits,channels=n*384,rate=hits/(384*n),exact=exact,accepted=accepted,accepted_wrong=wrong)
 print('Verified',len(rows),'orders and basis controls.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 prior_controls()
