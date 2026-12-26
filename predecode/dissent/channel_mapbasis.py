"""Prior projection and fourth-moment frame controls on existing paired packets."""
from channel_boundary import *
MAPPATH=Path('results/channel_mapbasis');MAPPATH.mkdir(exist_ok=True,parents=True)
NAMES=('map0','map1','map1_ratios','map_plane','uncentered4')
def maximal(X,bias):
 # MAP Algorithm 2, using the rank dimension of the projected identity.
 d=X.shape[1];r=np.linalg.norm(X,axis=1)
 levels=np.unique(r)[::-1]
 if len(levels)<d:raise ValueError('Not enough distinct projected groups')
 dirs=[];margins=[]
 for value in levels[:d]:
  a=(r==value).astype('d')+bias
  u=X.T@a
  for _ in range(2):
   for t in dirs:u-=t*(u@t)
  gap=np.linalg.norm(u)
  if gap<1.e-10:raise ValueError('Degenerate canonical direction')
  margins.append(float(gap));dirs.append(u/gap)
 B=X@np.column_stack(dirs)
 assert np.allclose(B.T@B,np.eye(d))
 return B,min(margins)
def describe(U):
 a,x=maximal(U,0.);b,y=maximal(U,1.)
 u=U.sum(0);u/=np.linalg.norm(u)
 Z=U@np.linalg.qr(u[:,None],mode='complete')[0]
 E,z=maximal(Z[:,1:],0.)
 r=(U**2).sum(1)
 V=(U.T*r)@U
 G=U@np.linalg.eigh((V+V.T)/2)[1]
 def components(P):return np.stack([zscore(abs(v)) for v in P.T])
 features=dict(map0=components(a),map1=components(b),map1_ratios=moment_order.relative_features(b),
               map_plane=moment_order.relative_features(np.column_stack([Z[:,0],E])),uncentered4=components(G))
 return features,min(x,y,z)
def paired(K,H,seed):
 rng=np.random.default_rng(seed)
 q=[]
 for M in [K,H]:
  _,V=eig(M)
  U=V[:,:3]
  direct,gap=describe(U)
  rotated,_=describe(U@np.linalg.qr(rng.standard_normal((3,3)))[0])
  drift={m:float(abs(direct[m]-rotated[m]).max()) for m in NAMES}
  assert max(drift.values())<1.e-4
  q.append((direct,gap,drift))
 s=Solver(K,H)
 maps={m:result(s,q[0][0][m],q[1][0][m]) for m in NAMES}
 measurements={m:graph_accept(s.A,s.B,pi) for m,pi in maps.items()}
 return maps,measurements,min(u[1] for u in q),max(max(u[2].values()) for u in q)
def one_method(l):
 file=MAPPATH/(l+'.npz')
 if file.exists():return
 left,right,p,nx,ny=inputs(l,'main')
 seed=1390547+LANGUAGES.index(l)
 maps,tests,gap,err=paired(decode(left,'f16'),decode(right,'f16'),seed)
 hits={m:int(sum(p[v]==np.arange(D))) for m,v in maps.items()}
 out=dict(permutation=p,seed=seed,metrics=json.dumps(tests),n=ny,
          min_norm=gap,rotation_drift=err,left_sha=digest(left),right_sha=digest(right))
 for m,pi in maps.items():out['map_'+m]=pi.astype('int16')
 save(file,**out)
 print(l,ny,hits,flush=True)
def summary():
 groups=defaultdict(list);rows=[];totals=[]
 for l in LANGUAGES:
  left,right,p,nx,ny=inputs(l,'main')
  with np.load(MAPPATH/(l+'.npz')) as f:z=dict(f)
  assert str(z['left_sha'])==digest(left) and str(z['right_sha'])==digest(right)
  assert np.array_equal(p,z['permutation'])
  for m,(ok,fit) in json.loads(str(z['metrics'])).items():
   pi=z['map_'+m];assert np.array_equal(np.sort(pi),np.arange(D))
   hits=int(sum(p[pi]==np.arange(D)))
   row=dict(language=l,method=m,n=ny,hits=hits,channels=D,exact=int(hits==D),accepted=int(ok),
            accepted_wrong=int(ok and hits<D),cos=fit,min_norm=float(z['min_norm']),drift=float(z['rotation_drift']))
   rows.append(row)
   for label in ('all','adequate' if ny>=400 else 'small',group(l)):groups[label,m].append(row)
 for (label,m),pool in groups.items():
  values={k:sum(r[k] for r in pool) for k in ('hits','channels','exact','accepted','accepted_wrong')}
  t=dict(group=label,method=m,maps=len(pool),rate=values['hits']/values['channels'],**values)
  totals.append(t)
  if label in ('adequate','all'):print(t,flush=True)
 dump('channel_mapbasis_rows',rows);dump('channel_mapbasis_summary',totals)
if __name__=='__main__':
 for l in LANGUAGES:one_method(l)
 summary()
