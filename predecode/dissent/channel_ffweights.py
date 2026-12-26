"""Static subspace and unit diagnostics for E5's last residual compensation."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from safetensors import safe_open
import csv,hashlib,time
D=384
PATH=Path('../cache/multilingual-e5-small/model.safetensors')
RESULTS=Path('results')
def write(name,items):
 with (RESULTS/('channel_ffweights_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def get(f,layer,name):
 return f.get_tensor('encoder.layer.'+str(layer)+'.'+name).astype('d')
def reference(f):
 g=get(f,11,'output.LayerNorm.weight')
 with np.load('../data/e5/massive_e5.npz') as e:x=e['en_dose'].astype('d')
 sd=x.std(0);Z=(x-x.mean(0))/sd
 val,Q=np.linalg.eigh(Z.T@Z/len(x))
 A=(g/sd)[:,None]*Q[:,1:3]
 A-=A.mean(0)
 return np.linalg.qr(A)[0]
def candidates(f,j,C):
 D=C.shape[0]
 w1=get(f,j,'intermediate.dense.weight')
 b1=get(f,j,'intermediate.dense.bias')
 w2=get(f,j,'output.dense.weight')
 g=get(f,j,'attention.output.LayerNorm.weight')
 b=get(f,j,'attention.output.LayerNorm.bias')
 output=C.T@w2;input_=w1@C
 matrices={}
 for name,M in [('output',output),('input',input_.T)]:
  w,V=np.linalg.eigh(M@M.T);assert w.min()>-1.e-6
  matrices[name+'_weak']=(V,w)
  matrices[name+'_strong']=(V[:,::-1],w[::-1])
 mu=w1@b+b1
 var=np.sum(((w1*g)@C)**2,axis=1)
 def expected(v):
  a=1.+v
  t=mu/np.sqrt(a)
  return ndtr(t)+mu*np.exp(-.5*t*t)/np.sqrt(2*np.pi)/a**1.5
 for tag,d in [('half',np.ones(len(mu))*.5),('local',expected(0.)),('gaussian',expected(var))]:
  M=(output*d)@w1
  B=M@C
  w,U=np.linalg.eigh(.5*(B+B.T))
  matrices[tag+'_symmetric']=(U,w)
  J=((C.T+M)*g)@C
  w,U=np.linalg.eigh(J@J.T)
  matrices[tag+'_residual']=(U,np.sqrt(w.clip(min=0.)))
 return matrices,output,input_.T
def run():
 with PATH.open('rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()=='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
 C=np.linalg.qr(np.ones((D,1)),mode='complete')[0][:,1:]
 assert np.allclose(C.T@C,np.eye(D-1)) and np.allclose(C.sum(0),0.)
 rows=[];units=[];strength=[];archive={}
 with safe_open(str(PATH),framework='numpy') as f:
  Q=reference(f)
  assert np.allclose(Q.sum(0),0.)
  archive['reference']=Q
  T=C.T@Q
  for j in range(12):
   start=time.process_time()
   models,A,B=candidates(f,j,C)
   for label,(M,w) in models.items():
    paired=T.T@M
    for k in (1,2,4,8,16,32):
     singular=np.linalg.svd(paired[:,:k],compute_uv=False)
     rec=dict(layer=j,method=label,rank=k,cos_first=singular[0],cos_second=singular[1] if len(singular)>1 else 0.,mass=.5*(singular**2).sum(),value1=w[0],value2=w[1],value3=w[2])
     rows.append(rec)
    if j==11:archive[label]=C@M[:,:2]
   for tag,M in [('output',A),('input',B)]:
    score=(T.T@M).T
    power=np.sum(score**2,axis=1)
    lengths=np.sum(M**2,axis=0)
    cs=np.sqrt(power/lengths.clip(min=1.e-20))
    for k in range(len(power)):
     units.append(dict(layer=j,branch=tag,unit=k,first=score[k,0],second=score[k,1],projection=np.sqrt(power[k]),length=np.sqrt(lengths[k]),cosine=cs[k],share=power[k]/power.sum()))
    ix=np.argsort(-power)
    for k in (1,2,4,8,16,32,64,128):
     strength.append(dict(layer=j,branch=tag,count=k,power_share=power[ix[:k]].sum()/power.sum(),max_cosine=max(cs),highest_cosine_unit=int(cs.argmax()),highest_power_unit=int(ix[0])))
   print(j,round(time.process_time()-start,1),{r['method']:round(r['mass'],5) for r in rows if r['rank']==2 and r['layer']==j},flush=True)
 write('rows',rows);write('units',units);write('strength',strength)
 np.savez_compressed(RESULTS/'channel_ffweights_planes.npz',**archive)
if __name__=='__main__':run()
