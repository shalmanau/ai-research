"""Linear and even parts of the final FFN, exact up to floating-point rounding."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import csv,time
from channel_branch import directions,cohort,branches,ff,load_weights,t,Tokenizer,ROOT,digest,HASH,D
from channel_synthetic import random_inputs,SEED
OUT=Path('results/channel_odd');OUT.mkdir(exist_ok=True,parents=True)
SETS=['en','ko','ell','uniform','white']
SCALES=np.array([0.,.9,1.,1.1,2.])
def weights(model,j,name):
 return model.w['encoder.layer.'+str(j)+'.'+name].numpy().astype('d')
def rows(name,items):
 with (OUT.parent/f'channel_odd_{name}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def empirical(model,H):
 gamma=weights(model,11,'output.LayerNorm.weight')
 A=H[:,1:4]*gamma[:,None]
 A-=A.mean(0)
 return A/np.linalg.norm(A,axis=0)
def static(model,A):
 C=np.linalg.qr(np.ones((D,1)),mode='complete')[0][:,1:]
 coords=C.T@A
 plane=np.linalg.qr(coords[:,:2])[0]
 rng=np.random.default_rng(815535)
 control=[]
 for j in range(12):
  t0=time.process_time()
  g=weights(model,j,'attention.output.LayerNorm.weight')
  V=(C.T@weights(model,j,'output.dense.weight'))*.5
  W=weights(model,j,'intermediate.dense.weight')
  def check(tag,rep,alpha,M,gains):
   B=(C.T+alpha*M)
   if gains:B=B*g
   J=B@C
   val,U=np.linalg.eigh(J@J.T)
   s=np.sqrt(np.clip(val,0.,None));Q=U[:,:2]
   cs=np.linalg.svd(plane.T@Q,compute_uv=False)
   ss=np.linalg.norm(coords.T@J,axis=1)
   rec=dict(layer=j,label=tag,replicate=rep,alpha=alpha,gains=int(gains),s1=s[0],s2=s[1],s3=s[2],median=np.median(s),gap=s[2]-s[1],cos1=cs[0],cos2=cs[1],mass=.5*(cs**2).sum(),effective2=ss[0],effective3=ss[1],effective4=ss[2])
   control.append(rec)
   return C@Q,s[:2]
  base=V@W
  for alpha in ([0.,.5,.9,1.,1.1,1.5,2.] if j==11 else [0.,1.]):
   for active in (True,False):
    U,s=check('reference',0,alpha,base,active)
    if alpha==1. and active and j==11:
     best=U,s
     with np.load('results/channel_ffweights_planes.npz') as e:
      assert np.allclose(np.linalg.svd(U.T@e['half_residual'],compute_uv=False),1.)
  if j==11:
   for label in ('permuted','signed'):
    for idx in range(32):
     Z=V[:,rng.permutation(len(W))] if label=='permuted' else V*rng.choice([-1.,1.],size=len(W))
     check(label,idx,1.,Z@W,True)
  print('static',j,round(time.process_time()-t0,1),flush=True)
 assert len(control)==122
 rows('static',control)
 np.savez(OUT/'basis.npz',empirical=A,static=best[0],s=best[1])
 return best
def data(model,tok,l):
 if l in SETS[:3]:
  ids,text,ref=cohort(l)
  order,lens,R,F=branches(model,tok,text)
  return ids[order],lens,R,F,ref[order]
 lens=np.repeat(12,512)
 if l=='uniform':
  seq=random_inputs('uniform12',1536,SEED,model.c['vocab_size'])[:512].copy()
  chunks=[ff(model,t.from_numpy(x),t.ones((len(x),12),dtype=t.bool)) for x in np.split(seq,8)]
  R,F=(np.vstack(z).astype('d') for z in zip(*chunks))
 elif l=='white':
  v=np.random.default_rng(818345).standard_normal((12*512,D))
  v-=v.mean(1,keepdims=True)
  v/=np.sqrt((v*v).mean(1,keepdims=True)+model.c['layer_norm_eps'])
  R=v*weights(model,11,'attention.output.LayerNorm.weight')+weights(model,11,'attention.output.LayerNorm.bias')
  F=None
 return np.arange(512),lens,R,F,None
def solve(model,tok,l,H,A,U,s):
 t0=time.process_time()
 ids,length,R,F,original=data(model,tok,l)
 print(l,'forward',int(length.sum()),round(time.process_time()-t0,1),flush=True)
 B=np.column_stack([A,U])
 assert np.allclose(B.sum(0),0.) and np.allclose(np.linalg.norm(B,axis=0),1.)
 start=np.r_[0,np.cumsum(length)[:-1]]
 def pool(z):return np.add.reduceat(z,start,axis=0)/length[:,None]
 def w(name):return weights(model,11,name)
 W=w('intermediate.dense.weight')
 V=w('output.dense.weight')
 b=w('attention.output.LayerNorm.bias')
 b1=w('intermediate.dense.bias')
 b2=w('output.dense.bias')
 gamma=w('output.LayerNorm.weight')
 beta=w('output.LayerNorm.bias')
 base=W@b+b1
 f0=V@(base*ndtr(base))+b2
 e0=base*(ndtr(base)-.5)
 Odd=np.empty_like(R);Even=np.empty_like(R);Full=np.empty_like(R)
 for i in range(0,len(R),512):
  slots=slice(i,i+512)
  u=R[slots]@W.T+b1
  c=ndtr(u)
  Odd[slots]=.5*(u-base)@V.T
  Even[slots]=(u*(c-.5)-e0)@V.T
  Full[slots]=(u*c)@V.T+b2
 total=float(abs(Full-(f0+Odd+Even)).max())
 assert total<1.e-10,total
 first=float(abs(F-Full).max()) if F is not None else -1.
 def output(z):
  x=R+z
  x-=x.mean(1,keepdims=True)
  x/=np.sqrt((x*x).mean(1,keepdims=True)+model.c['layer_norm_eps'])
  z=pool(x)*gamma+beta
  return z/np.linalg.norm(z,axis=1,keepdims=True)
 X=output(Full)
 err=float(abs(X-original).max()) if original is not None else -1.
 assert err<5.e-5,err
 proj=np.stack([(R-b)@B,Odd@B,Even@B])
 pooled=np.stack([pool(x) for x in proj])
 raw_power=[]
 for R0 in [R-b,Odd,Even]:
  raw_power.append([R0.var(0).sum(),pool(R0).var(0).sum()])
 score=[];cos=[]
 for term in (Odd,Even,Odd+Even):
  P=[];C=[]
  for a in SCALES:
   Y=output(Full+(a-1.)*term)
   C.append((X*Y).sum(1));P.append(Y@H[:,1:4])
  score.append(P);cos.append(C)
 np.savez_compressed(OUT/f'{l}.npz',idx=ids,length=length,proj=proj,pooled=pooled,power=raw_power,scale=SCALES,score=score,cos=cos,s=s,error_ref=err,error_float=first,error_identity=total)
 print(l,'verified',err,first,total,'CPU',round(time.process_time()-t0,1),flush=True)
def main():
 model=load_weights();assert HASH['tokenizer.json']==digest(ROOT/'tokenizer.json')
 tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_padding();tok.no_truncation()
 H,val=directions();A=empirical(model,H)
 if (OUT/'basis.npz').exists() and (OUT.parent/'channel_odd_static.csv').exists():
  with np.load(OUT/'basis.npz') as e:
   assert np.allclose(e['empirical'],A)
   U,s=e['static'],e['s']
 else:U,s=static(model,A)
 for l in SETS:
  if not (OUT/f'{l}.npz').exists():solve(model,tok,l,H,A,U,s)
if __name__=='__main__':main()
