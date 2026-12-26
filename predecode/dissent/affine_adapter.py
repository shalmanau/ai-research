"""Fit terminal gain/bias from archived vectors and measure migration to a new gallery."""
from pathlib import Path
import numpy as np
from affine_update import normalize,rewrite
from affine_adjust import encode,brackets
from affine_rotation import get,representations
from channel_audit import raw,canon,replay_head,predict,LANGS
import sys,time,hashlib
D=384
ROOT=Path('results/affine_adapter');ROOT.mkdir(exist_ok=True,parents=True)
SAVE=ROOT/'fit.npz';CACHE=Path('../data/e5/massive_e5.npz')
TRIALS=(5,15,30,60)
MODES=('stale','fp32','fp16_nearest','fp16_constant','fp16_measured','fp16_actual','int8_nearest','int8_constant','int8_measured','int8_actual')
def atomic(path,x):
 partial=path.with_suffix('.partial.npz')
 np.savez_compressed(partial,**x);partial.replace(path)
def labels(lang,sp,ids,names=None):
 data=raw('intents',lang,sp);known=sorted(set(r['label'] for r in data.values())) if names is None else list(names)
 assert len(known)==60
 return np.array([known.index(data[j]['label']) for j in ids],dtype='i2'),known
def audit(tag,ids,bank):
 rows=raw('massive','en',tag)
 return np.array([canon(rows[j]['text']) in bank for j in ids])
def direct(info,gn,bn):
 import torch
 from torch.nn import functional as F
 r=get(Path('data/lineage/e5m.npz'))
 ids=np.r_[info['bank'],info['queries']]
 idx=np.argsort(r['idx'])[np.searchsorted(np.sort(r['idx']),ids)]
 assert np.array_equal(r['idx'][idx],ids)
 params={k:torch.from_numpy(r[k]) for k in ('residual','W','b','V','c')}
 new=[]
 with torch.inference_mode():
  for x in torch.split(params['residual'],512):
   f=F.gelu(F.linear(x,params['W'],params['b']))
   h=x+F.linear(f,params['V'],params['c'])
   z=F.layer_norm(h,(D,),torch.from_numpy(gn.astype('f')),torch.from_numpy(bn.astype('f')),eps=1.e-12)
   new.append(z)
  y=torch.stack([q.mean(dim=0) for q in torch.cat(new).split(r['length'].tolist())])
  return F.normalize(y,dim=1).numpy()[idx]
def analysis(x,info):
 g,b=info['gain'],info['bias'];w=1./g;B=w@b
 return (x@w)/B
def candidate(x,v,kind,t,c,info):
 a=np.exp(t.astype('d'))
 if kind=='post':
  f=lambda q:normalize(q*a+c)
  return f(x),f(v),dict(gain=a,bias=c)
 g,b=info['gain'],info['bias']
 gn=(a*g).astype('f');bn=(a*b+4.75*c.astype('d')).astype('f')
 f=lambda q:rewrite(q,g,b,gn,bn)
 return f(x),f(v),dict(gain=gn,bias=bn)
def adapt(x,y,v,vy,kind,info):
 import torch as t
 import torch.nn.functional as F
 x_=t.tensor(x,dtype=t.float32)
 y_=t.tensor(y,dtype=t.int64)
 off=~t.eye(len(x),dtype=t.bool)
 same=(y_[:,None]==y_[None,:])&off
 allowed=same.any(dim=1)
 flag=t.tensor(4.75*analysis(x,info) if kind=='terminal' else np.ones(len(x)),dtype=t.float32)[:,None]
 steps={k:[] for k in ('iteration','temp_inverse','correct','post','bias','pred','penalty','loss')}
 for temp in (35,70):
  log_a=t.zeros(D,requires_grad=True);shift=t.zeros(D,requires_grad=True)
  solver=t.optim.Adam([dict(params=[log_a],lr=.02),dict(params=[shift],lr=.001)],foreach=False)
  for step in range(1,61):
   solver.zero_grad()
   z=F.normalize(x_*log_a.exp()+shift*flag,dim=1)
   scores=(z@z.T)*temp
   logtotal=t.logsumexp(t.where(off,scores,-t.inf),dim=1)
   loghit=t.logsumexp(t.where(same,scores,-1e20),dim=1)
   penalty=.02*(log_a.square().mean()+shift.square().sum())
   loss=(logtotal[allowed]-loghit[allowed]).mean()+penalty
   loss.backward();solver.step()
   if step in TRIALS:
    A=log_a.detach().numpy().copy();c=shift.detach().numpy().copy()
    X,V,params=candidate(x,v,kind,A,c,info)
    pred=y[(V@X.T).argmax(1)]
    rec=dict(iteration=step,temp_inverse=temp,correct=int((pred==vy).sum()),post=A,bias=c,pred=pred,penalty=float(penalty.detach()),loss=float(loss.detach()))
    for k in steps:steps[k].append(rec[k])
    print(kind,temp,step,rec['correct'],flush=True)
 result={k:np.asarray(u) for k,u in steps.items()}
 best=int(result['correct'].argmax());result['best']=best
 X,V,p=candidate(x,v,kind,result['post'][best],result['bias'][best],info)
 assert np.array_equal(y[(V@X.T).argmax(1)],result['pred'][best])
 return result,p
def fit():
 if SAVE.exists():return
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 info=get(Path('results/affine/e5m.npz'))
 raw_,x,_,_,_=representations('e5m',info)
 ids=np.r_[info['bank'],info['queries']]
 assert len(set(ids))==1536 and x.shape==(1536,D)
 y,names=labels('en','train',ids)
 with np.load(CACHE) as e:
  valid=e['en_validation_ids'];v=e['en_validation'].astype('d')
 assert len(set(valid))==2033 and not set(ids)&set(valid)
 vy,_=labels('en','validation',valid,names)
 rows=raw('massive','en','train','en_dose');bank=[canon(rows[i]['text']) for i in ids]
 cfg=dict(ids=ids,names=names,y=y,valid=valid,vy=vy,vdup=audit('validation',valid,set(bank)),duplicates=len(bank)-len(set(bank)),
          vx_sha=hashlib.sha256(v.tobytes()).hexdigest(),x_sha=info['source_sha'],baseline=y[(v@x.T).argmax(1)],
          radius=info['radius'],g=info['gain'],b=info['bias'])
 assert np.array_equal(cfg['radius'],np.linalg.norm(raw_,axis=1))
 for kind in ('post','terminal'):
  train,model=adapt(x,y,v,vy,kind,info)
  cfg.update({kind+'_'+k:z for k,z in train.items()})
  cfg[kind+'_a']=model['gain'];cfg[kind+'_c']=model['bias']
 cfg['fresh']=fresh=direct(info,cfg['terminal_a'],cfg['terminal_c'])
 cfg['old']=x.astype('f')
 recon=rewrite(x,cfg['g'],cfg['b'],cfg['terminal_a'],cfg['terminal_c'])
 print('Max error',np.linalg.norm(recon-fresh,axis=1).max(),'vs unadapted',np.linalg.norm(x-fresh,axis=1).mean(),flush=True)
 assert np.max(np.linalg.norm(recon-fresh,axis=1))<.001
 atomic(SAVE,cfg)
def gallery(cfg):
 x=cfg['old'].astype('d');r=cfg['radius']
 g,b,gn,bn=[cfg[k] for k in ('g','b','terminal_a','terminal_c')]
 gallery={'stale':x,'fp32':rewrite(x,g,b,gn,bn)}
 for f in ('fp16','int8'):
  q=brackets(x,f)[2]
  gallery[f+'_nearest']=rewrite(q,g,b,gn,bn)
  gallery[f+'_constant']=normalize((gn/g)*q+(bn-(gn/g)*b)/r.mean())
  for mode,rad in [('measured',None),('actual',r)]:
   z=encode(x,g,b,f,rad)
   q=z.astype('d') if f=='fp16' else z[0].astype('d')*z[1].astype('d')[:,None]
   gallery[f+'_'+mode]=rewrite(q,g,b,gn,bn)
 assert tuple(gallery)==MODES
 return gallery
def proto(z,hot,q):
 present=np.flatnonzero(hot.sum(0));return present[(q@normalize(hot[:,present].T@z).T).argmax(1)].astype('i2')
def test():
 cfg=get(SAVE);bank=gallery(cfg);x=cfg['old'].astype('d');y=cfg['y']
 hot=np.eye(60)[y];assert list(cfg['names'][hot.sum(0)==0])==['cooking_query']
 x0=x.mean(0);post=lambda a:normalize(a*cfg['post_a']+cfg['post_c'])
 names,W=replay_head(cfg['ids'],cfg['old']);assert np.array_equal(names[1],cfg['names'])
 original=raw('massive','en','train','en_dose')
 texts=set(canon(original[j]['text']) for j in cfg['ids'])
 fresh=cfg['fresh'].astype('d')
 start=time.process_time()
 with np.load(CACHE) as e:
  for lang in LANGS:
   path=ROOT/(lang+'.npz')
   if path.exists():continue
   ids=e[lang+'_test_ids'];v=e[lang+'_test'].astype('d')
   assert len(set(ids))==2974 and not ((set(cfg['ids'])|set(cfg['valid']))&set(ids))
   truth,_=labels(lang,'test',ids,names[1])
   z=dict(ids=ids,truth=truth,canonical=audit('test',ids,texts),source_sha=hashlib.sha256(v.tobytes()).hexdigest())
   Q=rewrite(v,cfg['g'],cfg['b'],cfg['terminal_a'],cfg['terminal_c'])
   for tag,db,q in [('old',x,v),('center',normalize(x-x0),normalize(v-x0)),('post',post(x),post(v)),('terminal',fresh,Q)]:
    z[tag+'_prototype']=proto(db,hot,q)
    sim=q@db.T
    z[tag+'_nearest']=sim.argmax(1).astype('i2')
   ref=sim.copy();nn=z['terminal_nearest']
   ii=np.arange(len(Q));sim[ii,nn]=-np.inf
   second=sim.argmax(1);z['second']=second.astype('i2')
   z['margin']=ref[ii,nn]-ref[ii,second]
   z['head']=predict(cfg['old'],W,v.astype('f'))[1]
   for tag,db in bank.items():
    scores=Q@db.T
    z[tag+'_id']=pred=scores.argmax(1).astype('i2')
    gap=np.abs(scores-ref)
    z[tag+'_mae']=gap.mean(1)
    z[tag+'_max']=gap.max(1)
    z[tag+'_regret']=ref[ii,nn]-ref[ii,pred]
    z[tag+'_bank_l2']=np.linalg.norm(db-fresh,axis=1)
    assert np.all((z['margin']<=2*z[tag+'_max'])|(pred==nn))
   atomic(path,z)
   print(lang,'seconds',round(time.process_time()-start,1),flush=True)
if __name__=='__main__':
 if 'train' in sys.argv:fit()
 if 'test' in sys.argv:test()
