"""Liu, Scaglione and Wai (2306.15747), spectral controls on identical E5 matrices."""
from channel_null import *
from collections import defaultdict
OUT_CLASSIC=Path('results/channel_classic')
OUT_CLASSIC.mkdir(exist_ok=True,parents=True)
SPECTRA=('small','second','third')
WIDTHS=(1,2,3,4,8,16,32,64,128)
def rank(e):
 return int(np.sum(np.abs(e)>len(e)*np.finfo('d').eps*np.abs(e).max()))
def length(a,b):
 d=len(a);h=(10.*d)**-2
 # Both spectra are descending. Algorithm 3 stops when gap/sqrt(k) <= h.
 for k in range(1,min(rank(a),rank(b))):
  if min(a[k-1]-a[k],b[k-1]-b[k])/np.sqrt(k)<=h:return k
 return min(rank(a),rank(b))
def penalty(x,y):return -2*(zscore(x)[:,None]-zscore(y)[None,:])**2
def infer(K,H):
 a,A=np.linalg.eigh(K.astype('d'));b,B=np.linalg.eigh(H.astype('d'))
 A=np.abs(A);B=np.abs(B)
 k=length(a[::-1],b[::-1])
 maps={}
 for name,i in [('full',D),('liu',k)]+[('top'+str(n),n) for n in WIDTHS]+[('bottom'+str(n),-n) for n in WIDTHS]:
  span=slice(-i,None) if i>0 else slice(0,-i)
  S=A[:,span]@B[:,span].T
  maps[name]=c.mapping(S)
 low=lambda x:np.linalg.norm(x[:,:2],axis=1)
 high=lambda x:np.linalg.norm(x[:,-2:],axis=1)
 x,y=low(A),low(B)
 pi=np.empty(len(x),'int64');pi[np.argsort(x)]=np.argsort(y)
 maps['weak2_sort']=pi
 L=penalty(x,y)
 solver=Solver(K,H)
 maps['weak2_cost']=c.mapping(L)
 maps['weak2_init']=c.mapping(c.sink(solver.v+L))
 maps['strong2_graph']=solver.prior(penalty(high(A),high(B)))
 maps['split2_graph']=solver.prior(.5*(penalty(A[:,0],B[:,0])+penalty(A[:,1],B[:,1])))
 return maps,k
def one_case(e,l,r):
 path=OUT_CLASSIC/f'{l}_{r}.npz'
 if path.exists():return
 start=time.process_time()
 X,U,ids,cal,p,mid=calibrated(e,l,r)
 maps,k=infer(c.corr(X),c.corr(U))
 with np.load(SAVE/path.name) as f:
  assert np.array_equal(f['source'],ids) and np.array_equal(f['target'],cal) and np.array_equal(f['permutation'],p)
  maps['weak2_graph']=f['map_bottom2'];maps['mid']=f['map_mid']
 data=dict(source=ids,target=cal,permutation=p,chosen=k)
 counts={}
 for name,pi in maps.items():
  data['map_'+name]=pi.astype('int16');counts[name]=int(sum(p[pi]==np.arange(D)))
 np.savez_compressed(path,**data)
 print(l,r,round(time.process_time()-start,1),k,counts,flush=True)
def report_classic():
 rows=[];summary=[];g=defaultdict(list)
 for r in SPECTRA:
  for l in LANGS:
   path=OUT_CLASSIC/f'{l}_{r}.npz'
   if not path.exists():continue
   with np.load(path) as f:z=dict(f)
   assert not set(z['source'])&set(z['target'])
   for name in sorted(v[4:] for v in z if v.startswith('map_')):
    pi=z['map_'+name]
    assert np.array_equal(np.sort(pi),np.arange(D))
    hit=int(sum(z['permutation'][pi]==np.arange(D)))
    rows.append(dict(language=l,condition=r,method=name,hits=hit,channels=D,chosen=int(z['chosen'])))
    g[name].append(hit)
 for m,v in g.items():
  item=dict(method=m,runs=len(v),hits=sum(v),channels=D*len(v),rate=sum(v)/(D*len(v)),perfect=sum(x==D for x in v))
  summary.append(item)
  print(m,item['hits'],round(item['rate']*100,2),item['perfect'])
 dump('channel_classic_rows',rows);dump('channel_classic_summary',summary)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   for r in SPECTRA:
    for l in LANGS:one_case(e,l,r)
 report_classic()
