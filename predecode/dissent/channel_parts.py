"""Ablate weak descriptor, prior strength and graph usage separately."""
from channel_shift import *
from channel_classic import length,WIDTHS
import repair_order
PART=Path('results/channel_parts')
PART.mkdir(exist_ok=True,parents=True)
def terms(d,method):
 if method in ('abs_raw','abs_ratio'):return feature(d,method)
 if method in ('r2','r3','q2','q3'):v=abs(d[method])
 elif method=='p2':v=np.hypot(d['q1'],d['q2'])
 elif method=='p3':v=np.hypot(np.hypot(d['q1'],d['q2']),d['q3'])
 elif method=='length':v=np.hypot(d['q2'],d['q3'])
 elif method=='length_ratio':v=np.hypot(d['r2'],d['r3'])
 else:raise KeyError(method)
 return zscore(v)[None,:]
def match(K,H,rounded=False):
 s=Solver(K,H);a=spectral(K);b=spectral(H)
 maps={};descr={};costs={}
 for tag in ['abs_raw','abs_ratio']+([] if rounded else ['r2','r3','q2','q3','length','length_ratio']):
  x=terms(a,tag);y=terms(b,tag)
  descr[tag]=(x,y)
  L=-np.sum((x[:,:,None]-y[:,None,:])**2,axis=0)
  costs[tag]=L
  maps[tag+'_8']=s.prior(L*8)
  maps[tag+'_alone']=c.mapping(8*L)
  if not rounded and tag in ('abs_raw','abs_ratio'):maps[tag+'_2']=s.prior(L*2)
 cli=repair_order.align(K,H,'ratios')
 assert np.array_equal(cli['order'],maps['abs_ratio_8'])
 check={key:cli[key] for key in ('fit','passes_assignment','source_gap','target_gap')}
 if rounded:return maps,descr,check
 for tag in ['p2','p3']:
  pi=np.empty(D,'int64')
  x=terms(a,tag)[0];y=terms(b,tag)[0]
  pi[np.argsort(x,kind='stable')]=np.argsort(y,kind='stable')
  maps[tag+'_sort']=pi
 for name in ['raw','fine','coarse','joint']:maps[name]=c.mapping(next(c.algo(K,H,name,steps=20))[1])
 eig,A=np.linalg.eigh(K.astype('d'));val,B=np.linalg.eigh(H.astype('d'))
 A=abs(A);B=abs(B)
 k=length(eig[::-1],val[::-1]);check['liu_k']=k
 for name,width in [('full',D),('liu',k)]+[('top'+str(v),v) for v in WIDTHS]+[('bottom'+str(v),-v) for v in WIDTHS]:
  span=slice(-width,None) if width>0 else slice(0,-width)
  maps[name]=c.mapping(A[:,span]@B[:,span].T)
 return maps,descr,check
def one(e,tat,l):
 path=PART/(l+'.npz')
 if path.exists():return
 start=time.process_time()
 with np.load(TARGET/f'{l}_tat.npz') as f:z=dict(f)
 p=z['permutation']
 assert np.array_equal(z['source'],e['en_dose_ids']) and len(z['target'])==512
 K=c.corr(e['en_dose']);H=c.corr(tat[LANGMAP[l]+'_x'][z['target']][:,p].copy())
 out=dict(source=z['source'],target=z['target'],permutation=p)
 diagnostics={}
 for precision in ['F32','F16']:
  A,B=(K,H) if precision=='F32' else (K.astype('e').astype('f'),H.astype('e').astype('f'))
  maps,desc,notes=match(A,B,rounded=precision=='F16')
  if precision=='F32':
   assert np.array_equal(maps['abs_ratio_8'],z['map_proposed'])
   assert np.array_equal(maps['abs_ratio_alone'],z['map_cost'])
   for tag in ['mid','weak2','second','initial']:maps[tag]=z['map_'+tag]
  # End of inference.
  inv=np.argsort(p)
  notes['graph_delta']=float(np.linalg.norm(A-B[np.ix_(inv,inv)])/np.linalg.norm(A))
  for tag,(x,y) in desc.items():
   for j,(u,v) in enumerate(zip(x,y)):notes[f'corr_{tag}_{j}']=float(np.corrcoef(u,v[inv])[0,1])
  diagnostics[precision]=notes
  for key,pi in maps.items():out['map_'+precision+'_'+key]=pi.astype('int16')
 out['diagnostics']=json.dumps(diagnostics)
 np.savez_compressed(path,**out)
 print(l,round(time.process_time()-start,1),{m:hit(z,out['map_F32_'+m]) for m in ['abs_raw_8','abs_ratio_8','r2_8','r3_8','joint','full','liu']},flush=True)
def aggregate_parts():
 rows=[];summary=[];g=defaultdict(list);info=[]
 for l in DEV+HELD:
  path=PART/(l+'.npz')
  if not path.exists():continue
  with np.load(path) as a:z=dict(a)
  group='dev2' if l in DEV else 'held12'
  met=json.loads(str(z['diagnostics']))
  for prec,cards in met.items():info.append(dict(language=l,group=group,precision=prec,**cards))
  for key in sorted(k for k in z if k.startswith('map_')):
   _,prec,m=key.split('_',2)
   n=hit(z,z[key])
   rows.append(dict(language=l,group=group,precision=prec,method=m,hits=n,channels=D))
   g[group,prec,m].append(n)
 for (group,prec,m),hits in sorted(g.items()):
  item=dict(group=group,precision=prec,method=m,languages=len(hits),hits=sum(hits),channels=D*len(hits),rate=np.mean(hits)/D,perfect=sum(x==D for x in hits))
  summary.append(item)
  if group=='held12':print(prec,m,item['hits'],item['perfect'])
 dump('channel_parts_rows',rows);dump('channel_parts_summary',summary);dump('channel_parts_mechanism',info)
if __name__=='__main__':
 if 'aggregate' not in sys.argv:
  with np.load('../data/e5/massive_e5.npz') as e,np.load(TAT/'tatoeba_e5.npz') as tat:
   for l in DEV+HELD:one(e,tat,l)
 aggregate_parts()
