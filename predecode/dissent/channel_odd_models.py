"""Static prediction of weak directions in four post-LayerNorm GELU encoders."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
import csv,hashlib,json
ROOT=Path('results')
MODELS={'en':'all-MiniLM-L6-v2','ru':'rubert-tiny2','zh-CN':'bge-small-zh-v1.5','en_e5':'multilingual-e5-small'}
def record(name,rows):
 with (ROOT/('channel_odd_models_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def digest(file):
 with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pairs(l,name,hashes):
 if l=='en_e5':
  p=Path('../data/e5/massive_e5.npz')
  hashes[str(p)]=digest(p)
  with np.load(p) as e:
   assert not set(e['en_dose_ids'])&set(e['en_train_ids'])
   yield 'mean',e['en_dose'],e['en_train']
  return
 keys=[];vec=[]
 for split in ['test','validation']:
  p=Path('../cache')/f'embed_{l}_{l}_massive_{split}.npz'
  hashes[str(p)]=digest(p)
  with np.load(p) as e:keys.extend(e['ids'].astype('int64'));vec.extend(e['vec'])
 x=np.asarray(vec)
 assert len(set(keys))==len(x)==2048
 inv={k:i for i,k in enumerate(keys)}
 for readout,k in [('mean',1),('CLS',0)]:
  p=ROOT/f'channel_models/{name}_{l}_all_{readout}.npz'
  hashes[str(p)]=digest(p)
  with np.load(p) as e:
   si=np.array([inv[i] for i in e['source_ids']]);ti=np.array([inv[i] for i in e['target_ids']])
   assert len(set(si))==len(si)==1024 and len(set(ti))==len(ti)>512 and not set(si)&set(ti)
   assert np.array_equal(si,np.arange(1024))
  yield readout,x[si,k],x[ti,k]
def static(name,hashes):
 p=Path('../cache')/name
 for f in [p/'config.json',p/'model.safetensors']:hashes[str(f)]=digest(f)
 config=json.loads((p/'config.json').read_text())
 assert config['hidden_act']=='gelu'
 with safe_open(str(p/'model.safetensors'),framework='numpy') as f:
  def get(s):
   key=f'encoder.layer.{config["num_hidden_layers"]-1}.'+s
   keys=[k for k in f.keys() if k.endswith(key)]
   assert len(keys)==1
   return f.get_tensor(keys[0]).astype('d')
  g=get('attention.output.LayerNorm.weight');gamma=get('output.LayerNorm.weight')
  V=get('output.dense.weight');W=get('intermediate.dense.weight')
 d=len(g)
 C=np.linalg.qr(np.ones((d,1)),mode='complete')[0][:,1:]
 U=C.T@V
 M=.5*U@W
 out={}
 for method,A in [('odd',C.T+M),('zero',C.T),('reverse',C.T-M),('no_skip',M),('output',None)]:
  J=(A*g)@C if A is not None else U
  val,Q=np.linalg.eigh(J@J.T)
  perm=slice(None,None,-1) if method=='output' else slice(None)
  out[method]=(C@Q[:,perm][:,:8],np.sqrt(val[perm][:9].clip(min=0.)))
 return gamma,out
def observed(z,gamma):
 x=z.astype('d')
 assert np.allclose((x*x).sum(1),1.,atol=2.e-6)
 sd=x.std(0)
 assert (sd>0).all() and (abs(gamma)>0).all()
 u=(x-x.mean(0))/sd
 val,Q=np.linalg.eigh(u.T@u/len(u))
 V=(gamma/sd)[:,None]*Q[:,:9]
 V-=V.mean(0)
 cos=abs((sd/gamma)@Q[:,0])/np.linalg.norm(sd/gamma)
 for k in (1,2,4,8,'three'):
  a=V[:,:3] if k=='three' else V[:,1:1+k]
  count=2 if k=='three' else k
  u,s,_=np.linalg.svd(a,full_matrices=False)
  rank=min(count,int(np.linalg.matrix_rank(a)))
  yield str(k),u[:,:rank],dict(requested=count,rank=rank,basis_norm1=s[0],basis_norm_last=s[count-1],ln_cos=cos,e1=val[0],e2=val[1],e3=val[2],e4=val[3])
def compare(A,B,k):
 s=np.linalg.svd(A.T@B,compute_uv=False)
 return dict(mass=(s*s).sum()/k,cos1=s[0] if len(s) else 0.,cos_last=s[-1] if len(s)==k else 0.)
def main():
 rows=[];stability=[];hashes={}
 for l,name in MODELS.items():
  g,weights=static(name,hashes)
  for readout,x,y in pairs(l,name,hashes):
   prev={}
   for stage,z in [('source',x),('target',y),('combined',np.concatenate([x,y]))]:
    for k,A,spec in observed(z,g):
     n=spec['requested']
     label=dict(model=name,language=l,readout=readout,dimensions=len(g),k=k)
     if stage=='source':prev[k]=A
     if stage=='target':stability.append(dict(**label,**compare(prev[k],A,n)))
     summary={}
     for m,(U,sv) in weights.items():
      res=compare(A,U[:,:n],n)
      row=dict(**label,stage=stage,count=len(z),method=m,**spec,**res,s1=sv[0],s2=sv[1],s3=sv[2],s4=sv[3],s_at_k=sv[n-1],s_next=sv[n])
      rows.append(row);summary[m]=round(float(res['mass']),6)
      if l=='en_e5' and stage=='source' and k=='2' and m=='odd':assert abs(row['mass']-.98431419)<1.e-6
     if k=='2':print(name,readout,stage,len(z),summary,flush=True)
 assert len(rows)==7*3*5*5 and len(stability)==7*5
 record('rows',rows);record('split',stability)
 (ROOT/'channel_odd_models_hashes.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':main()
