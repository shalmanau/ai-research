"""Observe four residual states from a single frozen model pass. No changes to pooling."""
import time,resource
START=time.process_time()
from span_encode import ROOT,plan,save,load,load_corpus,LM,t,models_or_fail,Packing
from pathlib import Path
import numpy as np
import torch.nn.functional as F
import gc,sys

SIGNALS=('raw0','raw_mid','raw_end','sym_end','mid','end','delta','last','offdiag','exact')
class TraceLM(LM):
 def forward(self,ids,mask):
  w=self.w;B,L=ids.shape
  def norm(x,k):
   return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],self.c['layer_norm_eps'])
  def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
  x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
  x=norm(x,'embeddings.LayerNorm')
  depth=self.c['num_hidden_layers'];states=[x]
  for j in range(depth):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return linear(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
   out=F.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+linear(out.transpose(1,2).reshape(B,L,384),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+linear(F.gelu(linear(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
   if j+1 in (depth//2,depth-1,depth):states.append(x)
  m=mask[:,:,None].float()
  return F.normalize((x*m).sum(1)/m.sum(1),dim=1),states

def norm(x):return F.normalize(x,dim=-1,eps=1.e-8)
def local(x,mask):
 m=mask[:,:,None].float()
 return norm(x-(x*m).sum(1,keepdim=True)/m.sum(1,keepdim=True))
def eligible(ids,mask,begin,dot):
 lengths=mask.long().sum(1)
 positions=t.arange(mask.shape[1])[None,:]
 return (positions>=begin)&(positions<lengths[:,None]-1)&(ids!=dot)
def pair_scores(q,doc,qids,dids,qmask,dmask,qpre,dpre,dot):
 qok=eligible(qids,qmask,qpre,dot);dok=eligible(dids,dmask,dpre,dot)
 same=qids[:,:,None]==dids[:,None,:]
 def pool(dots,masked=False,reverse=False):
  permitted=dok[:,None,:]&qok[:,:,None]
  if masked:permitted=permitted&~same
  if reverse:dots=dots.transpose(1,2);permitted=permitted.transpose(1,2)
  scores=dots.masked_fill(~permitted,-2.).amax(2)
  best=t.where(scores< -1.5,0.,scores)
  size=(dok if reverse else qok).float().sum(1).clamp(min=1)
  return best.sum(1)/size
 def dot_table(x,y):
  return t.bmm(x,y.transpose(1,2))
 def plain(pos):return dot_table(norm(q[pos]),norm(doc[pos]))
 sig=[pool(plain(0)),pool(plain(1))]
 end=plain(3)
 p=pool(end);r=pool(end,reverse=True)
 h=t.where(p+r>1.e-7,2*p*r/(p+r).clamp(min=1.e-7),0.)
 sig.extend((p,h))
 qm=local(q[1],qmask);dm=local(doc[1],dmask)
 ql=local(q[3],qmask);dl=local(doc[3],dmask)
 sig.extend([pool(dot_table(qm,dm)),pool(dot_table(ql,dl))])
 delta=dot_table(norm(ql-qm),norm(dl-dm))
 final=dot_table(norm(ql-local(q[2],qmask)),norm(dl-local(doc[2],dmask)))
 sig.extend([pool(delta),pool(final),pool(delta,masked=True),pool(same.float())])
 return t.stack(sig,dim=1).numpy()

def question_states(lm,pack,data,reference):
 prefix='query:' if lm.key=='e5' else ''
 begin=1+len(lm.tok.encode(prefix,add_special_tokens=False).ids)
 text=[(prefix+' ' if prefix else '')+s for s in data['queries']]
 base=[z.ids for z in lm.tok.encode_batch(text)]
 ids=[z if len(z)<=64 else z[:63]+[pack.sep] for z in base]
 assert all(z[0]==pack.cls and z[-1]==pack.sep for z in ids)
 n=len(ids);d=max(map(len,ids))
 rows=t.full((n,d),pack.pad,dtype=t.long)
 mask=t.zeros((n,d),dtype=t.bool)
 for i,row in enumerate(ids):
  rows[i,:len(row)]=t.tensor(row)
  mask[i,:len(row)]=True
 states=t.zeros((4,n,d,384))
 pred=np.zeros((n,384),dtype='f')
 order=np.argsort(np.asarray(list(map(len,ids))),kind='stable')
 for j in range(0,n,32):
  idx=order[j:j+32];width=max(len(ids[k]) for k in idx)
  vec,hid=lm.forward(rows[idx,:width],mask[idx,:width])
  pred[idx]=vec.numpy()
  for k,hidden in enumerate(hid):states[k,idx,:width]=hidden
 qerr=float(np.max(np.linalg.norm(pred-reference,axis=1)))
 assert qerr<1.e-4
 return states,rows,mask,begin,qerr

@t.inference_mode()
def measure(lm,task,packer,candidates,data,queries):
 path=ROOT/f'{task}_{lm.key}_pack.npz'
 tfile=ROOT/f'{task}_{lm.key}_trace.npz'
 if tfile.exists() and path.exists():return
 start=time.process_time()
 ids,details=packer.prepare(candidates,'pack')
 lengths=details['lengths'];n=len(lengths)
 idx=np.argsort(lengths,kind='stable')
 qstate,qids,qmask,begin,qerr=question_states(lm,packer,data,queries)
 cache=tfile.with_name(tfile.stem+'.checkpoint.npz')
 if cache.exists():
  part=load(cache)
  assert str(part['digest'])==details['digest']
  scores=part['scores'];features=part['features'];first=int(part['offset'])
  elapsed=float(part['elapsed']);match=float(part['match']);forward=float(part['forward'])
 else:
  scores=np.full(n,np.nan,dtype='f');features=np.full((n,len(SIGNALS)),np.nan,dtype='f')
  first=0;elapsed=match=forward=0.
 print(task,lm.key,'pack',n,'pairs',int(lengths.sum()),'tokens','query replay error',qerr,flush=True)
 for j in range(first,n,32):
  rows=idx[j:j+32]
  k=int(lengths[rows].max())
  source=np.ascontiguousarray(ids[rows,:k],dtype='i8')
  mask=np.arange(k)[None,:]<lengths[rows,None]
  source=t.from_numpy(source);mask=t.from_numpy(mask)
  qs=candidates['qid'][rows].astype('i8')
  t0=time.process_time()
  vector,hidden=lm.forward(source,mask)
  scores[rows]=np.sum(vector.numpy()*queries[qs],axis=1)
  t1=time.process_time();forward+=t1-t0
  l=int(qmask[qs].sum(1).max())
  features[rows]=pair_scores(qstate[:,qs,:l],hidden,qids[qs,:l],source,qmask[qs,:l],mask,begin,len(packer.preamble),packer.dot)
  match+=time.process_time()-t1
  end=j+len(rows)
  if end%512==0 or end==n:
   save(cache,scores=scores,features=features,offset=end,digest=details['digest'],elapsed=elapsed+time.process_time()-start,
        match=match,forward=forward)
   print(task,lm.key,'pack',end,'of',n,'forward',round(forward,1),'late',round(match,1),'CPU',round(time.process_time()-START,1),flush=True)
 assert np.isfinite(scores).all() and abs(scores).max()<=1.00001
 assert np.isfinite(features).all() and abs(features).max()<2.001
 if path.exists():
  prev=load(path)
  assert prev['digest']==details['digest'] and np.max(abs(prev['scores']-scores))<1.e-6
 else:save(path,**details,scores=scores,cpu=elapsed+time.process_time()-start,task=task,key=lm.key,mode='pack')
 save(tfile,features=features,names=SIGNALS,match=match,forward=forward,qerr=qerr,digest=details['digest'],trace_bytes=qstate.numel()*4,
      peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def run(tasks):
 ROOT.mkdir(exist_ok=True)
 for key in ('mini','e5'):
  models_or_fail(Path('../cache'),key,False)
  lm=TraceLM(key)
  for task in tasks:
   data,bank=load_corpus(task,64)
   candidates=plan(task,key,data,bank)
   packer=Packing(key,lm.tok,data['docs'],data['titles'],data['queries'])
   measure(lm,task,packer,candidates,data,bank[key]['queries'])
   packer.load.cache_clear()
   del packer,bank,data,candidates
   gc.collect()
  del lm
  gc.collect()
if __name__=='__main__':run(sys.argv[1:] or ['scifact','nfcorpus'])
