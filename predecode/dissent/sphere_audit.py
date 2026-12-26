"""Exploratory audit of weak eigenvectors, LayerNorm and row normalization."""
from channel_null import params,D,dump
import numpy as np
from collections import defaultdict
def norm(x):return np.linalg.norm(x)
def unit(x):
 assert norm(x)>1e-12
 return x/norm(x)
def normalized(X):return X/np.linalg.norm(X,axis=1,keepdims=True)
def cos(x,y):return float(unit(x)@unit(y))
def corr(x,y):return cos(x-x.mean(),y-y.mean())
def modalities(X,seed,g,b):
 yield 'base',X
 rng=np.random.default_rng(seed)
 yield 'radial',X*np.exp(.2*rng.normal(size=(len(X),1))-.02)
 w=1/g;axis=unit(w)
 amp=np.sqrt(np.mean(X.var(0)))
 lifted=X+amp*rng.normal(size=(len(X),1))*axis
 yield 'lift',normalized(lifted)
 gain=(b/g).sum()/(X@w)
 assert gain.min()>0 and np.isfinite(gain).all()
 yield 'before_l2',X*gain[:,None]
 mu=X.mean(0);Z=X-mu
 H=np.linalg.cholesky((Z.T@Z/len(X))+np.eye(D)*1e-14)
 yield 'gaussian',normalized(mu+rng.normal(size=X.shape)@H.T)
def diagnose(X,g,b,name):
 mean=X.mean(0);delta=X-mean;std=X.std(0)
 Z=delta/std;K=Z.T@Z/len(Z)
 e,u=np.linalg.eigh(K)
 q1,q2=u[:,0],u[:,1]
 w=1/g;dW=unit(std*w);dM=std*mean
 res=dM-q1*(dM@q1)
 y=unit(dM)
 # The exact identity holds for unit-length rows. Record the general
 # residual independently to reveal effects of finite precision.
 delta2=np.sum(delta*delta,axis=1)
 err=np.max(abs(2*(delta@mean)+delta2-delta2.mean()))
 ray=float(dM@K@dM)
 expect=.25*delta2.var()
 if name in ('base','lift','gaussian'):
  assert err<1.e-6
  assert abs(ray-expect)<2.e-8
 scalar=(X@w)
 frac=q2/np.copysign(abs(q1).clip(min=1e-7),q1)
 guess=frac/g;guess-=w*(guess@w)/(w@w)
 def sign_agreement(a,b):
  f=np.mean((a>0)==(b>0))
  return max(f,1.-f)
 fields=dict(n=len(X),ev0=e[0],ev1=e[1],ev2=e[2],ev7=e[7],min_gap=e[1]-e[0],second_gap=e[2]-e[1],
             gmin=np.min(abs(g)),negative_gains=int((g<0).sum()),b_sum=(b/g).sum(),raw_norm_mean=np.linalg.norm(X,axis=1).mean(),
             projection_mean=scalar.mean(),projection_sd=scalar.std(),identity_error=err,mean_norm=norm(mean),
             LN_cos1=abs(q1@dW),LN_cos2=abs(q2@dW),LN_R=float(dW@K@dW),
             mean_R=ray/(dM@dM),spherical_R=expect/(dM@dM),mean_cos1=abs(q1@y),mean_cos2=abs(q2@y),
             mean_cos12=norm(u[:,:2].T@y),mean_proj_cos2=abs(cos(q2,res)),
             mean_mass8=norm(u[:,:8].T@y)**2,mean_proj_R=float(res@K@res)/(res@res),
             mu_q2=abs(cos(mean,q2)),mu_ratio=abs(cos(mean,frac)),mu_gain_ratio=abs(cos(mean,guess)),
             mu_q2_sign=sign_agreement(mean,q2),mu_ratio_sign=sign_agreement(mean,frac),mu_gain_sign=sign_agreement(mean,guess),
             second_capacity=1./np.sum(q2**4),q2_peak=np.max(abs(q2)),q2_index=int(np.argmax(abs(q2))))
 return fields,dict(q1=q1,q2=q2,ratio=frac,mean=mean)
def main():
 g,b=params();rows=[];groups=defaultdict(list);cross=[];source={}
 langs='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
 with np.load('../data/e5/massive_e5.npz') as e:
  for j,l in enumerate(['en']+langs):
   if l!='en':assert not set(e['en_dose_ids'])&set(e[l+'_train_ids'])
   X=e['en_dose' if l=='en' else l+'_train'].astype('d')
   for n in ([1536] if l=='en' else [512,1536]):
    Z=normalized(X[:n])
    for name,V in modalities(Z,311009+n*17+j,g,b):
     f,d=diagnose(V,g,b,name)
     if l=='en':source[name]=d
     else:
      for k in d:
       f['cross_'+k]=abs(corr(d[k],source[name][k]))
       f['cross_abs_'+k]=corr(abs(d[k]),abs(source[name][k]))
      groups[n,name].append(f)
     rows.append(dict(language=l,condition=name,**f))
     if l in ('en','ru') and n==1536:
      print(l,n,name,{k:round(f[k],6) for k in ('ev0','ev1','ev2','LN_cos1','mean_cos1','mean_R','mean_proj_cos2','mu_q2','mu_ratio','mu_gain_ratio','second_capacity')},flush=True)
     if l=='en' and name=='base':
      print('First ten Q2 magnitudes',[(int(i),round(d['q2'][i],4),round(d['mean'][i],4),round(g[i],4)) for i in np.argsort(-abs(d['q2']))[:10]],flush=True)
 for (n,name),block in groups.items():
  values={k:np.mean([f[k] for f in block]) for k in block[0] if k not in ('n','q2_index')}
  cross.append(dict(n=n,condition=name,languages=len(block),**values))
  print(n,name,{k:round(values[k],5) for k in ('LN_cos1','mean_proj_cos2','mu_gain_ratio','cross_q2','cross_abs_q2','cross_ratio','cross_mean')},flush=True)
 dump('sphere_summary',cross);dump('sphere_rows',rows)
if __name__=='__main__':main()
