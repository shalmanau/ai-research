"""Frozen checkpoints with common architecture. Downloaded weights stay only in memory."""
from pathlib import Path
from types import SimpleNamespace
import csv,gc,hashlib,io,json,sys,time
import requests
import numpy as np
from scipy.special import ndtr
from safetensors.torch import load as load_bytes,load_file
from channel_branch import ff,t,Tokenizer,examples,ROOT,HASH,digest,D
SOURCE={
 'e5m':('intfloat/multilingual-e5-small','614241f622f53c4eeff9890bdc4f31cfecc418b3',HASH['model.safetensors']),
 'base':('microsoft/Multilingual-MiniLM-L12-H384','6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf','cce170910f4d4f3b45be025508f51ef1ad6a1de69f2d46dce7e4603ad31aaaeb'),
 'para':('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2','e8f8c211226b894fcb81acc59f3b34ba3efd5f42','eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b'),
 'en2':('intfloat/e5-small-v2','ffb93f3bd4047442299a41ebb6fa998a38507c52','45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1'),
 'en1':('intfloat/e5-small','e272f3049e853b47cb5ca3952268c6662abda68f','0e4a057e563dbc864f4b185928e7a925975bead9893c7a22c84fd224075e2031'),
 'mini':('sentence-transformers/all-MiniLM-L12-v2','a50ef00143b4d5391434df20ae11632588ac25be','d2d541e5f101695ae495eacd867a8d025ecfe8f9674fb23aa6cf93cdb60a5542'),
 'bge':('BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a','3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad')}
MULTI=('e5m','base','para')
WORK=Path('data/lineage');WORK.mkdir(exist_ok=True,parents=True)
OUT=Path('results/channel_lineage');OUT.mkdir(exist_ok=True,parents=True)
def write(name,items):
 with (OUT.parent/f'channel_lineage_{name}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def get(tag,file,expected=None):
 name,rev,_=SOURCE[tag]
 for attempt in range(4):
  try:
   with requests.get('https://huggingface.co/'+name+'/resolve/'+rev+'/'+file+'?download=true',stream=True,timeout=140) as r:
    if r.status_code!=200:raise ValueError(r.status_code)
    st=io.BytesIO();h=hashlib.sha256()
    for b in r.iter_content(2**20):
     st.write(b);h.update(b)
     if st.tell()>490000000:raise ValueError('excess size')
   if expected and h.hexdigest()!=expected:raise ValueError('digest')
   st.seek(0)
   return st
  except Exception as e:
   print('input',tag,file,attempt,type(e).__name__,flush=True)
   if attempt==3:raise RuntimeError('verified input unavailable for '+tag+' '+file) from None
   time.sleep(2**attempt)
def load(tag):
 if tag=='e5m':
  for k,h in HASH.items():assert digest(ROOT/k)==h
  data=(ROOT/'config.json').read_bytes()
  w=load_file(str(ROOT/'model.safetensors'))
 else:
  data=get(tag,'config.json').read()
  f='pytorch_model.bin' if tag=='base' else 'model.safetensors'
  with get(tag,f,SOURCE[tag][2]) as buf:
   if tag=='base':
    from legacy_base import load_pinned
    w=load_pinned(buf)
   else:w=load_bytes(buf.getvalue())
 c=json.loads(data)
 assert (c['hidden_size'],c['hidden_act'],c['layer_norm_eps'],c['num_hidden_layers'],c['num_attention_heads'],c['intermediate_size'])==(384,'gelu',1.e-12,12,12,1536)
 assert c['vocab_size']==(250037 if tag in MULTI else 30522)
 if 'state_dict' in w:w=w['state_dict']
 tensors={}
 for k,v in w.items():
  key=k.removeprefix('module.').removeprefix('bert.').replace('.LayerNorm.gamma','.LayerNorm.weight').replace('.LayerNorm.beta','.LayerNorm.bias')
  if key.startswith(('embeddings.','encoder.layer.')):tensors[key]=v.float()
 assert tensors['embeddings.word_embeddings.weight'].shape==(c['vocab_size'],D)
 return SimpleNamespace(c=c,w=tensors,config_hash=hashlib.sha256(data).hexdigest())
def sentences(tag):
 name,ids,text,h=next(a for a in examples('en','train',Path('data')) if a[0]=='en_dose')
 with np.load('../data/e5/massive_e5.npz') as e:
  assert np.array_equal(ids,e['en_dose_ids'])
 if tag in MULTI:
  data=(ROOT/'tokenizer.json').read_bytes()
  assert hashlib.sha256(data).hexdigest()==HASH['tokenizer.json']
 else:data=get('en2','tokenizer.json').read()
 tok=Tokenizer.from_str(data.decode());tok.no_padding();tok.no_truncation()
 seq=[q.ids for q in tok.encode_batch(['query: '+s for s in text])]
 lens=np.array(list(map(len,seq)))
 assert len(seq)==1536 and max(lens)<512
 order=np.argsort(lens,kind='stable')
 return ids[order],lens[order],[seq[i] for i in order],order,h,hashlib.sha256(data).hexdigest()
def capture(tag):
 path=WORK/(tag+'.npz')
 if path.exists():return
 start=time.process_time()
 idx,length,seq,order,raw,tok=sentences(tag)
 model=load(tag)
 print(tag,'ready',int(length.sum()),round(time.process_time()-start,1),flush=True)
 R=np.empty((length.sum(),D),'f');Y=np.empty_like(R);pos=0
 for i in range(0,len(seq),64):
  n=length[i:i+64]
  z=np.zeros((len(n),int(n.max())),dtype='int64')
  for j,q in enumerate(seq[i:i+64]):z[j,:n[j]]=q
  mask=np.arange(z.shape[1])[None,:]<n[:,None]
  x,y=ff(model,t.from_numpy(z),t.from_numpy(mask))
  R[pos:pos+len(x)]=x;Y[pos:pos+len(y)]=y;pos+=len(y)
 assert pos==len(R)
 def param(name):return model.w['encoder.layer.11.'+name].numpy().copy()
 pack={k:param(v) for k,v in dict(W='intermediate.dense.weight',b='intermediate.dense.bias',V='output.dense.weight',c='output.dense.bias',g='attention.output.LayerNorm.weight',gamma='output.LayerNorm.weight',beta='output.LayerNorm.bias').items()}
 meta=dict(checkpoint=SOURCE[tag],config=model.config_hash,tokenizer=tok,corpus=raw,torch=t.__version__,tokens=int(pos))
 del model;gc.collect()
 full=branch(R.astype('d'),pack,pack)
 err=float(abs(full-Y).max())
 assert err<5.e-5,err
 meta['branch_error']=err
 if tag=='e5m':
  with np.load('../data/e5/massive_e5.npz') as e:
   out=read(R.astype('d')+full,length,pack)
   ref=abs(out['mean']-e['en_dose'][order]).max()
   assert ref<5.e-5,ref
   meta['mean_error']=float(ref)
 print(tag,'checked',meta,round(time.process_time()-start,1),flush=True)
 meta=json.dumps(meta)
 np.savez(WORK/(tag+'.partial.npz'),residual=R,idx=idx,length=length,meta=meta,**pack)
 (WORK/(tag+'.partial.npz')).replace(path)
def branch(R,a,b):
 W=a['W'].astype('d');V=b['V'].astype('d')
 y=np.empty_like(R,dtype='d')
 for i in range(0,len(R),512):
  u=R[i:i+512]@W.T+a['b']
  y[i:i+512]=(u*ndtr(u))@V.T+b['c']
 return y
def read(total,length,a):
 U=total-total.mean(1,keepdims=True)
 U/=np.sqrt((U*U).mean(1,keepdims=True)+1.e-12)
 starts=np.r_[0,np.cumsum(length)[:-1]]
 def norm(v):
  x=v*a['gamma']+a['beta']
  return x/np.linalg.norm(x,axis=1,keepdims=True)
 return dict(mean=norm(np.add.reduceat(U,starts,axis=0)/length[:,None]),CLS=norm(U[starts]))
def plane(x,g):
 sd=x.std(0)
 assert (sd>0).all(),sd.min()
 Z=(x-x.mean(0))/sd
 val,Q=np.linalg.eigh(Z.T@Z/len(x))
 h=Q[:,1:3]/sd[:,None]
 A=g[:,None]*h;A-=A.mean(0)
 assert np.linalg.matrix_rank(A)==2
 A=np.linalg.qr(A)[0]
 return A,h,dict(e1=val[0],e2=val[1],e3=val[2],e4=val[3],ratio34=val[3]/val[2])
def static(a):
 C=np.linalg.qr(np.ones((D,1)),mode='complete')[0][:,1:]
 M=.5*(C.T@a['V'])@a['W']
 out={}
 for method,alpha in [('odd',1.),('reverse',-1.),('zero',0.)]:
  J=((C.T+alpha*M)*a['g'])@C
  val,U=np.linalg.eigh(J@J.T)
  out[method]=(C@U[:,:2],np.sqrt(val[:3].clip(min=0.)))
 return out
def mass(A,B):return .5*np.square(A.T@B).sum()
def suppress(R,S,A):
 x=R@A;y=S@A
 return float(y.var(0).sum()/x.var(0).sum())
def pack(tag,include=False):
 with np.load(WORK/(tag+'.npz')) as e:
  return {k:e[k] for k in e.files if include or k!='residual'}
def analyze(available):
 stat={};emp={};nat={};orig={};inputs={}
 records=[];links=[];edits=[]
 for tag in available:
  a=pack(tag,True)
  R=a.pop('residual').astype('d')
  inputs[tag]=json.loads(str(a['meta']))
  S=R+branch(R,a,a)
  state=read(S,a['length'],a)
  stat[tag]=static(a);emp[tag]={};nat[tag]=state if tag in MULTI else {}
  archive=dict(idx=a['idx'],length=a['length'])
  for mode,x in state.items():
   A,h,stats=plane(x,a['gamma'])
   emp[tag][mode]=A
   archive['A_'+mode]=A;archive['h_'+mode]=h
   if tag=='e5m':orig[mode]=(h,(x@h).var(0))
   for name,(U,s) in stat[tag].items():
    archive['U_'+name]=U
    records.append(dict(model=tag,readout=mode,method=name,**stats,s1=s[0],s2=s[1],s3=s[2],mass=mass(A,U),suppression=suppress(R,S,A)))
  np.savez_compressed(OUT/(tag+'.npz'),**archive)
  print(tag,'native',[(r['readout'],round(float(r['mass']),5)) for r in records if r['model']==tag and r['method']=='odd'],flush=True)
 for dest in available:
  for donor in available:
   for mode,A in emp[dest].items():
    links.append(dict(backbone=dest,donor=donor,readout=mode,measured=mass(A,emp[donor][mode]),static=mass(A,stat[donor]['odd'][0])))
 for dest in MULTI:
  if dest not in available:continue
  a=pack(dest,True)
  R=a.pop('residual').astype('d')
  variants=[('none','off',None,None)]
  for donor in MULTI:
   if donor not in available:continue
   b=pack(donor)
   variants.append((donor,'both',b,b))
   if donor!=dest:variants.extend([(donor,'first',b,a),(donor,'second',a,b)])
  for donor,mode,left,right in variants:
   S=R if mode=='off' else R+branch(R,left,right)
   state=read(S,a['length'],a)
   for readout,Y in state.items():
    X=nat[dest][readout];h,v=orig[readout]
    if donor==dest:assert np.allclose(Y,X,atol=2.e-12,rtol=0.)
    A,_,stats=plane(Y,a['gamma'])
    q=(Y@h).var(0)/v
    cs=(X*Y).sum(1)
    diag=dict(native_overlap=mass(A,emp[dest][readout]),e5_overlap=mass(A,emp['e5m'][readout]),suppression_e5=suppress(R,S,emp['e5m'][readout]),suppression_native=suppress(R,S,emp[dest][readout]),variance_ratio2=q[0],variance_ratio3=q[1],output_cos=cs.mean(),donor_overlap=mass(A,emp[donor][readout]) if donor!='none' else '',donor_static=mass(A,stat[donor]['odd'][0]) if donor!='none' else '')
    edits.append(dict(backbone=dest,donor=donor,mode=mode,readout=readout,**diag,**stats))
   print('swap',dest,donor,mode,round(float(edits[-2]['suppression_e5']),4),flush=True)
 write('native',records);write('cross',links);write('swaps',edits)
 (OUT/'inputs.json').write_text(json.dumps(inputs,indent=2))
if __name__=='__main__':
 t.set_num_threads(1);t.set_num_interop_threads(1)
 names=[q for q in sys.argv[1:] if q in SOURCE] or list(SOURCE)
 for tag in names:
  try:capture(tag)
  except Exception as e:
   print(tag,'capture failed',type(e).__name__,str(e)[:160],flush=True)
   if tag=='e5m':raise
  gc.collect()
 available=[q for q in names if (WORK/(q+'.npz')).exists()]
 print('Available',available,flush=True)
 if 'e5m' in available:analyze(available)
