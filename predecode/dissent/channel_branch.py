"""Decompose the last FFN, verify the identity and intervene before LayerNorm."""
from pathlib import Path
import numpy as np
from channel_synthetic import ROOT,D,load_weights
from kaggle_e5 import F,t,HASH,digest,Tokenizer,examples
import gzip,json,time
OUT=Path('results/channel_branch');OUT.mkdir(exist_ok=True,parents=True)
SCALES=np.array([0.,.5,.9,1.,1.1,1.5,2.])
def directions():
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose'].astype('d')
  assert not set(e['en_dose_ids'])&set(e['en_train_ids'])
 sd=train.std(0)
 vectors=(train-train.mean(0))/sd
 val,Q=np.linalg.eigh(vectors.T@vectors/len(vectors))
 return Q/sd[:,None],val
def cohort(l):
 if l=='en':
  _,idx,text,_=next(examples('en','train',Path('data')))
  with np.load('../data/e5/massive_e5.npz') as e:
   assert np.array_equal(idx,e['en_train_ids'])
   return idx[:512],text[:512],e['en_train'][:512]
 name='kor' if l=='ko' else 'ell'
 with np.load(f'results/channel_codec/{l}_0.npz') as old:idx=old['target']
 path=Path(f'data/tat.{name}.gz')
 meta=json.loads(Path('../data/tatoeba/tatoeba_e5.json').read_text())
 assert digest(path)==meta['langs'][name]['sha']
 text=[json.loads(line)["sentence1"].strip() for line in gzip.open(path,'rt')]
 with np.load('../data/tatoeba/tatoeba_e5.npz') as e:return idx,[text[j] for j in idx],e[name+'_x'][idx]
@t.inference_mode()
def ff(model,ids,mask):
 w=model.w;B,L=ids.shape
 def norm(x,k):return F.layer_norm(x,(D,),w[k+'.weight'],w[k+'.bias'],model.c['layer_norm_eps'])
 def dense(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
 x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
 x=norm(x,'embeddings.LayerNorm')
 for j in range(12):
  k='encoder.layer.'+str(j)+'.'
  def att(part):
   return dense(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
  a=F.scaled_dot_product_attention(att('query'),att('key'),att('value'),attn_mask=mask[:,None,None,:])
  x=norm(x+dense(a.transpose(1,2).reshape(B,L,D),k+'attention.output.dense'),k+'attention.output.LayerNorm')
  y=dense(F.gelu(dense(x,k+'intermediate.dense')),k+'output.dense')
  if j==11:return x[mask].numpy(),y[mask].numpy()
  x=norm(x+y,k+'output.LayerNorm')
def branches(model,tok,text):
 tokens=[t.ids for t in tok.encode_batch(['query: '+s for s in text])]
 lengths=np.array(list(map(len,tokens)))
 order=np.argsort(lengths,kind='stable')
 R=[];G=[]
 for i in range(0,len(order),64):
  ids=order[i:i+64]
  n=lengths[ids]
  v=np.full((len(ids),max(n)),tok.token_to_id('<pad>'),dtype='int64')
  for j,q in enumerate(ids):v[j,:n[j]]=tokens[q]
  m=np.arange(v.shape[1])[None,:]<n[:,None]
  r,g=ff(model,t.from_numpy(v),t.from_numpy(m))
  R.append(r);G.append(g)
 return order,lengths[order],np.vstack(R).astype('d'),np.vstack(G).astype('d')
def measure(model,tok,l,H,val):
 start=time.process_time()
 idx,text,ref=cohort(l)
 order,lens,R,G=branches(model,tok,text)
 print(l,'forward',int(lens.sum()),round(time.process_time()-start,1),flush=True)
 assert len(order)==len(lens)==512
 gamma,beta=[model.w['encoder.layer.11.output.LayerNorm.'+k].numpy().astype('d') for k in ['weight','bias']]
 A=gamma[:,None]*H
 A-=A.mean(0)
 positions=np.r_[0,np.cumsum(lens)[:-1]]
 def pool(z):return np.add.reduceat(z,positions,axis=0)/lens[:,None]
 def output(w):
  x=R+w
  x-=x.mean(1,keepdims=True)
  den=np.sqrt((x*x).mean(1,keepdims=True)+model.c['layer_norm_eps'])
  z=pool((x/den)*gamma+beta)
  length=np.linalg.norm(z,axis=1,keepdims=True)
  return z/length,den,length
 X,sig,L=output(G)
 err=float(abs(X-ref[order]).max())
 assert err<5e-5,err
 r=pool(R/sig)/L@A
 g=pool(G/sig)/L@A
 b=(beta@H)[None,:]/L
 residual=float(abs(X@H-r-g-b).max())
 assert residual<1e-8,residual
 print(l,'ref max',err,'identity',residual,flush=True)
 raw_r=pool(R)@A;raw_g=pool(G)@A
 scaled=[]
 for s in SCALES:
  Y=output(s*G)[0]
  scaled.append(Y@H)
 changes=[]
 for j in [2,3]:
  v=A[:,j-1];v=v/np.linalg.norm(v)
  f=G@v;f-=f.mean()
  rng=np.random.default_rng(173257+j)
  trials=[]
  for t_ in range(9):
   u=v
   if t_:
    u=rng.normal(size=D);u-=u.mean();u-=v*(u@v)
    u/=np.linalg.norm(u)
    assert abs(u@v)<1.e-10 and abs(u.sum())<1.e-10
   shift=f[:,None]*u
   assert np.isclose(np.linalg.norm(shift),np.linalg.norm(f),rtol=1.e-10)
   Y=output(G-shift)[0]
   trials.append(dict(proj=Y@H[:,j-1],rms=np.sqrt(np.mean((Y-X)**2)),delta=np.linalg.norm(shift)))
  changes.append(trials)
 archive={key:np.stack([[d[key] for d in group] for group in changes]) for key in changes[0][0]}
 np.savez_compressed(OUT/f'{l}.npz',idx=idx[order],lens=lens,raw_r=raw_r.astype('f'),raw_g=raw_g.astype('f'),r=r.astype('f'),g=g.astype('f'),b=b.astype('f'),
  scales=SCALES,scaled=np.stack(scaled).astype('f'),a_norm=np.linalg.norm(A,axis=0),eigenvalues=val,reference_error=err,identity_error=residual,**archive)
 print(l,'completed',round(time.process_time()-start,1),flush=True)
if __name__=='__main__':
 model=load_weights();assert HASH['tokenizer.json']==digest(ROOT/'tokenizer.json')
 tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'))
 tok.no_padding();tok.no_truncation()
 H,val=directions()
 for l in ['en','ko','ell']:
  if not (OUT/f'{l}.npz').exists():measure(model,tok,l,H,val)
