"""Prefix experiment for E5 with weight-predicted channel features."""
from channel_odd_packet import source,descriptor
from channel_synthetic import OUT as SYN,PACKETS,read_packet,ROOT,D,SEED,load_weights,batch,random_inputs
from channel_boundary import LANGUAGES,frames,save,Solver,result,graph_accept,decode,encode
from pathlib import Path
import covariance as c
import numpy as np
import csv,sys,time
OUT=Path('results/channel_odd_short');OUT.mkdir(exist_ok=True,parents=True)
SIZES=(16,32,64,128,256,384,512,768,1536)
DEV=('ru','ko')
def build():
 p=OUT/'source.npz'
 if p.exists():return
 model=load_weights()
 seq=random_inputs('uniform12',1536,SEED,model.c['vocab_size'])
 y=np.concatenate([batch(model,'uniform12',v) for v in np.split(seq,24)])
 assert y.shape==(1536,384)
 wire={str(n):np.frombuffer(encode(c.corr(y[:n]),'f16'),dtype='u1') for n in SIZES}
 K=read_packet(SYN/'uniform12.npz');U=decode(wire['1536'].tobytes(),'f16')
 discrep=int((K!=U).sum());error=float(abs(K-U).max())
 print('Original vs 1536 replay matrix changed cells',discrep,'max',error)
 save(p,changed=discrep,maxdiff=error,**wire)
def run():
 _,_,prior,_=source()
 full=descriptor(read_packet(SYN/'uniform12.npz'))
 with np.load(OUT/'source.npz') as raw:
  sources={n:decode(raw[str(n)].tobytes(),'f16') for n in SIZES}
 features={n:dict(empirical=descriptor(K),static=prior,large=full) for n,K in sources.items()}
 records=[]
 for l in list(DEV)+[v for v in LANGUAGES if v not in (*DEV,'tha')]:
  if l not in DEV and max(sum(r['hits'] for r in records if r['method']=='static' and r['language'] in DEV and r['n']==n) for n in (256,384))<384:break
  H=read_packet(PACKETS/(l+'_main.npz'))
  y=frames(H,False)[0]['moment3']
  sizes=SIZES if l in DEV else (128,256,384,512,1536)
  for n in sizes:
   start=time.process_time()
   out=OUT/f'{l}_{n}.npz'
   if not out.exists():
    s=Solver(sources[n],H)
    pred={};diag={}
    for m,x in features[n].items():
     pred[m]=result(s,x,y)
     diag[m]=graph_accept(s.A,s.B,pred[m])
    with np.load(PACKETS/(l+'_main.npz')) as z:p=z['permutation']
    save(out,permutation=p,**pred,**{m+'_accepted':int(d[0]) for m,d in diag.items()})
   with np.load(out) as z:
    p=z['permutation']
    for m in features[n]:
     pi=z[m];ok=int(z[m+'_accepted'])
     assert np.array_equal(np.sort(pi),np.arange(D))
     hits=int((p[pi]==np.arange(D)).sum())
     records.append(dict(language=l,n=n,method=m,hits=hits,slots=D,perfect=int(hits==D),accepted=ok,false_accept=int(ok and hits<D)))
   print(l,n,round(time.process_time()-start,1),[r['hits'] for r in records[-3:]],flush=True)
 with (OUT.parent/'channel_odd_short_rows.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
 print('Records',len(records))
if __name__=='__main__':
 flags=sys.argv[1:] or ['build','run']
 if 'build' in flags:build()
 if 'run' in flags:run()
