"""Alternative short codes with explicit row energy and no extra per-row payload."""
from pathlib import Path
import numpy as np
from affine_update import normalize
from affine_adjust import brackets,interval,step
from affine_rotation import representations,get,TAGS
from affine_edge import scales
import sys,time
OUT=Path('results/affine_energy')
OUT.mkdir(exist_ok=True,parents=True)
UNIT_ROOT=5.
HALF_ETA=1./8192.
I8_ETA=1./256.

def length(z,root,eta):
 n=np.linalg.norm(z,axis=1)
 if not np.all(n>0.):raise ValueError('Nonpositive row norm')
 return root*np.exp(np.log(n)/eta)

def energy_stage(x,axis,target):
 """Select FP16 neighbors with a prescribed row-dependent squared norm."""
 edges=brackets(x,'fp16')
 lo,hi,near,_=edges
 w=(lo+hi)*axis**2
 offset=target-((lo*axis)**2+(x-lo)*w).sum(axis=1)
 start,bound,excess=interval(x,w,edges,offset)
 T=target.astype(np.longdouble)
 def report(q):
  actual=((q*axis).astype(np.longdouble)**2).sum(axis=1)
  error=np.asarray(abs(actual-T),dtype='d')
  assert np.all(error<=bound+np.maximum(1.,target)*1.e-13)
  return dict(bound=bound,excess=excess,remain=error,changed=(q!=near).sum(axis=1).astype('i2'))
 q=start.copy();first=report(q)
 for i,row in enumerate(q):
  def residual():return float(T[i]-np.square((row*axis).astype(np.longdouble)).sum())
  delta=residual()
  for k in range(3):
   other=np.where(row==lo[i],hi[i],lo[i])
   changes=(other-row)*w[i]
   choice=step(changes,delta,True)
   if not choice or changes[choice].sum()==0:break
   prior=row[choice].copy();row[choice]=other[choice];trial=residual()
   if abs(trial)>=abs(delta):
    row[choice]=prior;break
   delta=trial
 assert np.all((q==lo)|(q==hi))
 stats=report(q)
 assert np.all(stats['remain']<=first['remain'])
 return [(near,{}),(start,first),(q,stats)]

def encode_half(y,r,root=UNIT_ROOT,eta=HALF_ETA):
 """For unit rows only, with an explicit positive radius available at write time."""
 x=np.asarray(y,dtype='d');radius=np.asarray(r,dtype='d')
 if x.ndim!=2 or radius.shape!=(len(y),) or min(radius)<=0 or not np.isfinite(radius).all() or root<=0 or eta<=0 or np.max(abs(np.linalg.norm(x,axis=1)-1))>1.e-5:raise ValueError('Expected finite unit rows, matching positive radii and positive scales')
 q,d=energy_stage(x,np.ones(x.shape[1]),(radius/root)**(2*eta))[-1]
 if np.any(d['excess']>0):raise ValueError('Desired energy outside FP16 intervals')
 return q.astype('<f2')

def energy_scale(x,r,axis,root,eta):
 lo,hi,near,scale=brackets(x,'int8')
 k=np.rint(near/scale.astype('d')[:,None]).astype('i1')
 n=np.linalg.norm(k*axis,axis=1)
 if not np.all(n>0.):raise ValueError('Zero code')
 raw=(r/root)**eta/n
 d=raw.astype('<f4')
 if not np.all((d>=np.finfo('f').tiny)&np.isfinite(d)):raise ValueError('Scale outside normal FP32')
 div=x/d.astype('d')[:,None]
 outside=np.sum((np.floor(div)!=k)&(np.ceil(div)!=k),axis=1).astype('i2')
 return k,d,dict(unbracketed=outside,fp32_error=d.astype('d')/raw-1.)

def encode_int(y,r,root=UNIT_ROOT,eta=I8_ETA):
 x=np.asarray(y,dtype='d');radius=np.asarray(r,dtype='d')
 if x.ndim!=2 or radius.shape!=(len(y),) or min(radius)<=0 or not np.isfinite(radius).all() or root<=0 or eta<=0 or np.max(abs(np.linalg.norm(x,axis=1)-1))>1.e-5:raise ValueError('Expected finite unit rows and matching positive radii')
 k,d,_=energy_scale(x,radius,np.ones(x.shape[1]),root,eta)
 return k,d

def ordinary_projection(x,r,g,C):
 """Uniform gain and zero bias only, one scale per row with an integer sum constraint."""
 _,_,near,s=brackets(x,'int8');s=s.astype('d')
 assert np.all(g==g[0]) and g[0]>0
 peak=C*g[0]/r
 old=peak/s
 div=x/s[:,None]
 oracle=np.clip(np.rint(old),np.floor(div).sum(1),np.ceil(div).sum(1))
 lower=abs(C/r-oracle*s/g[0])
 m=np.floor(old).astype('i8')
 d=np.where(m>0,peak/np.maximum(m,1),s).astype('f')
 assert np.all(d>=s)
 values=x/d.astype('d')[:,None]
 lo=np.floor(values);hi=np.ceil(values)
 amount=m-lo.sum(1)
 order=np.argsort(-(values-lo),axis=1,kind='stable')
 inv=np.argsort(order,axis=1)
 mask=(amount>=0)&(m>0)&(amount<=np.sum(hi-lo,axis=1))
 k=lo+(inv<amount[:,None])
 k[~mask]=np.rint(div[~mask]);d[~mask]=s[~mask]
 assert np.all((k[mask]==lo[mask])|(k[mask]==hi[mask]))
 assert np.all(k.sum(1)[mask]==m[mask]) and abs(k).max()<=127
 h=k.sum(1)*d.astype('d')/(g[0]*C)
 assert np.all(abs(1./(r[mask]*h[mask])-1.)<=2.**-24/(1.-2.**-24)+1.e-13)
 stats=dict(C=C,lower=lower,integer=m.astype('i2'),feasible=mask,ratio=d.astype('d')/s)
 return k.astype('i1'),d,h,stats

def policies(tag,raw,y,r,g):
 axis=scales(g)
 for key,source,root,eta in [('unit',y,UNIT_ROOT,HALF_ETA),('stress',y,UNIT_ROOT,1./2048.),('raw',raw,1.,1.)]:
  x=source/axis
  T=(r/root)**(2.*eta)
  for kind,(q,d) in zip(['near','interval','pair'],energy_stage(x,axis,T)):
   p=q.astype('<f2');z=p.astype('d')*axis
   assert np.array_equal(q,p.astype('d'))
   h=1./length(z,root,eta)
   yield 'fp16_'+key+'_'+kind,z,h,dict(d,bytes=p.nbytes//len(y),eta=eta,root=root)
 x=y/axis
 for label,root,eta in [('unit',UNIT_ROOT,I8_ETA),('wide',UNIT_ROOT,1./32.),('raw',1.,1.)]:
  k,scale,d=energy_scale(x,r,axis,root,eta)
  z=(k*axis)*scale.astype('d')[:,None]
  h=1./length(z,root,eta)
  assert np.all(abs(1./(r*h)-1.)<=(1.+2.**-24)**(1/eta)-1.+1.e-11)
  yield 'int8_'+label,z,h,dict(d,bytes=(k.nbytes+scale.nbytes)//len(y),eta=eta,root=root)
 if tag=='base':
  for mult,key in [(1./16.,'low'),(1.,'fixed'),(4.,'large'),(16.,'extreme')]:
   k,d,h,data=ordinary_projection(y,r,g,(len(g)**.5/254.)*mult)
   z=k*d.astype('d')[:,None]
   yield 'int8_offset_'+key,z,h,dict(data,bytes=(k.nbytes+d.nbytes)//len(y))

def study(tag):
 path=OUT/(tag+'.npz')
 if path.exists():return
 start=time.process_time();m=get(Path('results/affine')/(tag+'.npz'))
 raw,y,_,strip,donor=representations(tag,m)
 g=m['gain'];b=m['bias'];r=m['radius'];idx=slice(256,None)
 targets=[('strip',strip,np.ones_like(g),np.zeros_like(g)),('donor',donor,m['donor_gain'],m['donor_bias'])]
 reference=y[idx]@y[:256].T
 info=dict(source_sha=m['source_sha'],ids=np.r_[m['bank'],m['queries']],radius=r,scaled=int(np.sum(scales(g)!=1.)),old=reference.argmax(1).astype('i2'))
 for name,t,a,c in targets:
  info[name]=(t[idx]@t[:256].T).argmax(1).astype('i2')
  assert np.array_equal(info[name],m[name+'_reference'])
 for code,q,h,d in policies(tag,raw,y,r,g):
  print(tag,code,round(time.process_time()-start,1),flush=True)
  shift=d.get('C',0.)/len(g)
  if shift:
   assert np.all(b==0.) and np.all(g==g[0])
   x=q
  else:x=normalize(q)
  decoded=normalize(x-h[:,None]*g*shift)
  with np.errstate(divide='ignore',invalid='ignore'):err=abs(1./(h*r)-1.)
  d.update(h=h,error=err,input=np.linalg.norm(q-y,axis=1).astype('f'),angle=np.linalg.norm(decoded-y,axis=1).astype('f'))
  for key,old in [('raw',q),('decoded',decoded)]:
   sim=old[idx]@old[:256].T
   d[key+'_old']=sim.argmax(1).astype('i2')
   d[key+'_avg']=np.mean(abs(reference-sim),axis=1).astype('f')
   d[key+'_max']=np.max(abs(reference-sim),axis=1).astype('f')
  for name,t,a,c in targets:
   edited=normalize(x*(a/g)+h[:,None]*(c-a*(b/g+shift)))
   d[name+'_l2']=np.linalg.norm(edited[idx]-t[idx],axis=1).astype('f')
   d[name+'_fresh']=(edited[idx]@t[:256].T).argmax(1).astype('i2')
   d[name+'_both']=(edited[idx]@edited[:256].T).argmax(1).astype('i2')
  info.update({code+'_'+k:v for k,v in d.items()})
 tmp=OUT/(tag+'.partial.npz')
 np.savez_compressed(tmp,**info);tmp.replace(path)
def main():
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for tag in TAGS:
  if len(sys.argv)>1 and tag not in sys.argv[1:]:continue
  study(tag)
if __name__=='__main__':main()
