"""Remote evidence check. Neither the target nor its nearest r neighbors are replaced."""
from evaluate import *
from collections import defaultdict
def rotate(docs,same):
 unique=np.unique(docs)
 idx=np.arange(len(docs))
 rng=np.random.default_rng(50113)
 for j,d in enumerate(unique):
  group=np.where(docs==d)[0]
  if same:
   ix=rng.permutation(group)
   idx[ix]=np.roll(ix,1)
  else:
   out=np.where(docs==unique[(j+7)%len(unique)])[0]
   idx[group]=rng.choice(out,size=len(group),replace=len(group)>len(out))
 assert (idx!=np.arange(len(idx))).all()
 assert ((docs[idx]==docs)==same).all()
 return idx
@t.no_grad()
def infer(m,x):
 losses=[];pred=[]
 for v in x.long().split(24):
  y=m.pll(v);nll=F.cross_entropy(y.flatten(0,1),v.flatten(),reduction='none').reshape(v.shape)
  losses.append(nll);pred.append(y.argmax(-1))
 return t.cat(losses).numpy()/math.log(2),t.cat(pred).numpy()
def effects(m,x,d):
 losses,base=infer(m,x)
 orig=x.numpy()
 outputs={}
 for name,same in [('different',False),('same',True)]:
  donor=x[rotate(d,same)]
  def swap(a,b):
   return t.cat([a[:,:32],b[:,32:]],dim=1)
  changel,predl=infer(m,swap(x,donor))
  changer,predr=infer(m,swap(donor,x))
  out=np.concatenate([changel[:,:32],changer[:,32:]],axis=1)
  pred=np.concatenate([predl[:,:32],predr[:,32:]],axis=1)
  for radius in [1,3,7,15]:
   pos=np.arange(64)%32
   ok=(pos>=radius)&(pos<=31-radius)
   # Validate preservation of all local entries, including the target.
   for i in np.where(ok)[0]:
    patch=swap(x,donor) if i<32 else swap(donor,x)
    assert t.equal(x[:,i-radius:i+radius+1],patch[:,i-radius:i+radius+1])
   v=np.stack([losses,out,(base==orig),(pred==orig),(pred!=base)],axis=2)
   outputs[name+str(radius)]=v[:,ok].mean(1)
 return outputs
def describe(path):
 st=time.time()
 m,c=restore(path);assert m.N==64 and 'mlm' not in m.mode
 x,d=data(64,'test')
 out=effects(m,x,d)
 fn=SAVE/'scores'/(path.stem+'_remote.npz')
 np.savez_compressed(fn,docs=d,**out)
 print(path.stem,'elapsed',round(time.time()-st,2),flush=True)
def summary():
 rng=np.random.default_rng(49449)
 rows=[]
 for p in sorted((SAVE/'scores').glob('*_remote.npz')):
  z=np.load(p)
  d=z['docs']
  for key in z.files:
   if key=='docs':continue
   by=np.stack([z[key][d==i].mean(0) for i in np.unique(d)])
   base,altered,acc0,acc1,change=by.mean(0)
   diff=np.stack([by[:,1]-by[:,0],100*(by[:,2]-by[:,3])],1)
   ix=rng.integers(len(by),size=(20000,len(by)))
   lo,hi=np.percentile(diff[ix].mean(1),[2.5,97.5],axis=0)
   radius=int(''.join(i for i in key if i.isdigit()))
   rows.append(dict(model=p.stem[:-7],donor=key.rstrip('0123456789'),radius=radius,positions=len(d)*(64-4*radius),base_bpb=base,other_bpb=altered,cost_bpb=altered-base,lo_bpb=lo[0],hi_bpb=hi[0],base_acc=100*acc0,other_acc=100*acc1,cost_acc=100*(acc0-acc1),lo_acc=lo[1],hi_acc=hi[1],changed=100*change))
 if rows:
  with open(SAVE/'remote.csv','w') as stream:
   w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':
 for name in sys.argv[1:]:
  if not (SAVE/'scores'/(name+'_remote.npz')).exists():describe(Path('cache/ring')/(name+'.pt'))
  summary()
 summary()
