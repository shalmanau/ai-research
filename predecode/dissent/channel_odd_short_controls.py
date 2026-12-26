"""Ablate priors and graph steps on the short synthetic reference controls."""
from channel_odd_short import OUT as SHORT,source,descriptor,SEED,D,load_weights,batch,random_inputs,read_packet,PACKETS
from channel_boundary import LANGUAGES,frames,save,Solver,result,graph_accept,decode,encode
from pathlib import Path
import numpy as np
import covariance as c
import time,sys
OUT=Path('results/channel_short_controls');OUT.mkdir(parents=True,exist_ok=True)
LANGS=sorted(set(LANGUAGES)-{'ko','ru','tha'})
SIZES=(256,384)
def build():
 if (OUT/'sources.npz').exists():return
 model=load_weights()
 inputs={}
 for trial in range(3):
  now=SEED+trial
  ids=random_inputs('uniform12',384,now,model.c['vocab_size'])
  assert np.array_equal(ids,random_inputs('uniform12',1536,now,model.c['vocab_size'])[:384])
  if trial:
   x=np.concatenate([batch(model,'uniform12',u) for u in np.split(ids,6)])
   assert x.shape==(384,D)
   for n in SIZES:inputs[f'{trial}_{n}']=np.frombuffer(encode(c.corr(x[:n]),'f16'),dtype='u1')
  else:
   with np.load(SHORT/'source.npz') as z:
    for n in SIZES:inputs[f'0_{n}']=z[str(n)]
  print('Source seed',now,flush=True)
 prior=source()[2]
 mix=np.random.default_rng(651909).permutation(D)
 save(OUT/'sources.npz',**inputs,prior=prior,shuffle=mix)
def run():
 assert len(LANGS)==17
 with np.load(OUT/'sources.npz') as z:
  K={k:decode(z[k].tobytes(),'f16') for k in z.files if k[0].isdigit()}
  x=z['prior'];u=x[:,z['shuffle']]
 f={k:descriptor(M) for k,M in K.items()}
 for l in LANGS:
  H=read_packet(PACKETS/(l+'_main.npz'))
  y=frames(H,False)[0]['moment3']
  cost=-8*np.sum((x[:,:,None]-y[:,None,:])**2,axis=0)
  first=c.mapping(cost)
  for tag,M in K.items():
   out=OUT/f'{l}_{tag}.npz'
   if out.exists():continue
   start=time.process_time();s=Solver(M,H)
   pred=dict(graph=s.prior(0.),shuffled=result(s,u,y),cost=first,initial=c.mapping(c.sink(s.v+cost)))
   if tag.startswith('0_'):
    with np.load(SHORT/f"{l}_{tag.split('_')[-1]}.npz") as z:pred.update(static=z['static'],empirical=z['empirical'])
   else:pred.update(static=result(s,x,y),empirical=result(s,f[tag],y))
   decisions={m+'_ok':int(graph_accept(s.A,s.B,q)[0]) for m,q in pred.items()}
   with np.load(PACKETS/(l+'_main.npz')) as z:p=z['permutation']
   save(out,permutation=p,**decisions,**{m:q.astype('int16') for m,q in pred.items()})
   print(l,tag,round(time.process_time()-start,1),[int((p[q]==np.arange(D)).sum()) for q in pred.values()],flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['build','run']
 if 'build' in flags:build()
 if 'run' in flags:run()
