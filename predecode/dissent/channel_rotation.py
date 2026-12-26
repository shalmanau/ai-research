"""Separate weak eigenvector order from the rank boundary of a weak subspace."""
from channel_boundary import *
ROT=Path('results/channel_rotation');ROT.mkdir(exist_ok=True,parents=True)
ANGLES=(5,15,30,45,90)
def rot(t):
 r=np.deg2rad(t)
 x,y=np.cos(r),np.sin(r)
 return np.array([[x,-y],[y,x]])
def dense(rng):
 U,R=np.linalg.qr(rng.standard_normal((3,3)))
 return U*np.where(R.diagonal()<0,-1.,1.)[None,:]
def altered(U,i,j,G):
 V=U.copy()
 V[:,[i,j]]=U[:,[i,j]]@G
 return V
def moment(U,k=3):
 return moment_order.relative_features(moment_order.orient(U[:,:k])[0])
def direct(U):
 return moment_order.relative_features(U[:,:3])
def drift(a,b):return float(np.max(abs(a-b)))
def directions(U,V,r=3):
 P=U[:,:r];Q=V[:,:r]
 # Use projection residuals, not subtraction between nearly equal norms.
 return float(np.sqrt(2)*np.linalg.norm(Q-P@(P.T@Q)))
def mutate(H,b,W,i,j,G):
 R=W[:,[i,j]]
 Z=R@G
 delta=(Z*b[[i,j]])@Z.T-(R*b[[i,j]])@R.T
 d=np.linalg.norm(delta);expected=np.sqrt(2)*abs(b[i]-b[j])*abs(G[0,1])
 assert np.isclose(d,expected,atol=2.e-12,rtol=1.e-7)
 H0=H.astype('d')
 Z=H0+delta
 a=np.sqrt(Z.diagonal())
 Z=(Z/a[:,None]/a[None,:]).astype('f')
 return Z,float(d/np.linalg.norm(H0)),float(np.linalg.norm(Z-H0)/np.linalg.norm(H0))
def solve_only(left,right,seed,eligible):
 K,H=decode(left,'f16',D),decode(right,'f16',D)
 e,U=eig(K);v,V=eig(H)
 s=Solver(K,H)
 rng=np.random.default_rng(seed)
 x=moment(U);y=moment(V)
 maps={};diagnostics={}
 def run(m,solver,a,b,*,pre=0.,post=0.,dist=0.,err=0.,mc=0.,reuse=None):
  ans=result(solver,a,b) if reuse is None else maps[reuse]
  maps[m]=ans
  ok,cos=graph_accept(solver.A,solver.B,ans)
  diagnostics[m]=dict(accepted=ok,fit=cos,relative_before=pre,relative_after=post,
                      projector_delta=dist,descriptor_delta=err,mc_max=mc)
 run('base_moment',s,x,y)
 run('base_direct',s,direct(U),direct(V))
 a=U[:,:3];b=V[:,:3]
 controls={'signed_swap':(a,b[:,[0,2,1]]*np.array([-1.,1.,-1.])),
           'mix12':(a,altered(b,0,1,rot(45))),
           'mix23':(a,altered(b,1,2,rot(45))),
           'haar_target':(a,b@dense(rng)),
           'haar_both':(a@dense(rng),b@dense(rng))}
 worst=0.
 for j in range(32):
  worst=max(worst,drift(x,moment(a@dense(rng))),drift(y,moment(b@dense(rng))))
 assert worst<1.e-4
 for tag,(p,q) in controls.items():
  A,B=moment(p),moment(q)
  err=max(drift(A,x),drift(B,y))
  assert err<1.e-4
  run(tag+'_moment',s,A,B,dist=directions(b,q),err=err,mc=worst)
  A,B=direct(p),direct(q)
  err=max(drift(A,direct(a)),drift(B,direct(b)))
  run(tag+'_direct',s,A,B,dist=directions(b,q),err=err)
 if eligible:
  run('base_rank4',s,moment(U,4),moment(V,4))
  for angle in ANGLES:
   Q=altered(V[:,:4],2,3,rot(angle))
   f3,f4=moment(Q),moment(Q,4)
   d3=directions(V,Q);d4=directions(V,Q,4)
   assert np.isclose(d3,np.sqrt(2)*np.sin(np.deg2rad(angle))) and d4<1e-10
   dist4=drift(f4,moment(V,4))
   assert dist4<1e-4
   run('cross_'+str(angle),s,x,f3,dist=d3,err=drift(y,f3))
   run('rank4_'+str(angle),s,moment(U,4),f4,dist=d4,err=dist4,reuse='base_rank4')
  placebo=np.arcsin((v[3]-v[2])/(v[-1]-v[3]))
  for tag,i,j,G in [('swap23',1,2,rot(90)),('swap34',2,3,rot(90)),('matched4max',3,D-1,rot(np.rad2deg(placebo)))]:
   Z,pre,post=mutate(H,v,V,i,j,G)
   if tag=='swap34':same_norm=pre
   if tag=='matched4max':assert np.isclose(pre,same_norm,atol=1.e-12,rtol=1.e-7)
   _,Q=eig(Z)
   f=moment(Q);diff=directions(V,Q);u=Solver(K,Z)
   run('physical_'+tag,u,x,f,dist=diff,err=drift(y,f),pre=pre,post=post)
   if tag=='swap34':run('physical_graphonly',u,x,y,dist=diff,err=0.,pre=pre,post=post)
 return maps,diagnostics
def one_rotation(l):
 file=ROT/f'{l}.npz'
 if file.exists():return
 left,right,p,nx,ny=inputs(l,'main')
 start=time.process_time()
 seed=741984+71*LANGUAGES.index(l)
 outputs,notes=solve_only(left,right,seed,ny>=400)
 with np.load(OUT/f'{l}_main.npz') as raw:
  assert np.array_equal(raw['permutation'],p)
  for key,method in [('base_moment','moment3'),('base_direct','old_ratios')]+([('base_rank4','moment4')] if ny>=400 else []):
   assert np.array_equal(raw['map_'+method],outputs[key])
 meta=dict(seed=seed,permutation=p,target_n=ny,left_sha=digest(left),right_sha=digest(right),metrics=json.dumps(notes))
 for m,pi in outputs.items():meta['map_'+m]=pi.astype('int16')
 save(file,**meta)
 print(l,ny,round(time.process_time()-start,1),{m:int(sum(p[v]==np.arange(D))) for m,v in outputs.items() if not m.startswith('rank4_')},flush=True)
def summary_rotation():
 g=defaultdict(list);rows=[];summary=[]
 for l in LANGUAGES:
  f=ROT/f'{l}.npz'
  if not f.exists():continue
  left,right,p,nx,ny=inputs(l,'main')
  with np.load(f) as raw:z=dict(raw)
  assert np.array_equal(p,z['permutation']) and digest(left)==str(z['left_sha']) and digest(right)==str(z['right_sha'])
  for m,d in json.loads(str(z['metrics'])).items():
   pi=z['map_'+m];assert np.array_equal(np.sort(pi),np.arange(D))
   ref='base_direct' if m.endswith('_direct') else 'base_rank4' if m.startswith('rank4_') or m=='base_rank4' else 'base_moment'
   same=int(np.array_equal(z['map_'+ref],pi))
   h=int(np.sum(p[pi]==np.arange(D)))
   row=dict(language=l,group=group(l),method=m,target_n=ny,hits=h,channels=D,exact=int(h==D),same_as_base=same,accepted_wrong=int(d['accepted'] and h<D),**d)
   rows.append(row)
   for tag in [group(l),'all','adequate' if ny>=400 else 'small']:g[tag,m].append(row)
 for (tag,m),pool in g.items():
  n=len(pool);hits=sum(r['hits'] for r in pool)
  item=dict(group=tag,method=m,maps=n,hits=hits,channels=n*D,rate=hits/(n*D))
  item.update({k:sum(r[k] for r in pool) for k in ['exact','same_as_base','accepted','accepted_wrong']})
  item.update({'mean_'+k:np.mean([r[k] for r in pool]) for k in ['fit','relative_before','relative_after','projector_delta','descriptor_delta']})
  item.update({'max_'+k:max(r[k] for r in pool) for k in ['descriptor_delta','mc_max']})
  summary.append(item)
  if tag=='adequate':print(tag,m,hits,n*D,item['exact'],item['same_as_base'],flush=True)
 dump('channel_rotation_rows',rows);dump('channel_rotation_summary',summary)
if __name__=='__main__':
 if 'aggregate' not in sys.argv[1:]:
  for l in LANGUAGES:
   if (OUT/f'{l}_main.npz').exists():one_rotation(l)
 summary_rotation()
