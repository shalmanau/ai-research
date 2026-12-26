"""Linear through-block covariance priors. Source uses only encoder weights."""
from pathlib import Path
import numpy as np
from safetensors import safe_open
from scipy.special import ndtr
import csv,hashlib,time,json
from channel_odd_packet import source
from channel_boundary import LANGUAGES,frames,save,Solver,result,graph_accept,decode,encode
from channel_synthetic import PACKETS,read_packet,ROOT,D
OUT=Path('results/channel_weightgraph');OUT.mkdir(parents=True,exist_ok=True)
FAMILY=['odd','ffn','gaussian']
DEPTH=[1,2,4,8,12,'mix']
DEV=['ru','ko']
def build():
 I=np.eye(D);C=I-1./D
 M={f:I for f in FAMILY};items={f:[] for f in FAMILY}
 src=ROOT/'model.safetensors'
 # source() pins the whole checkpoint hash prior to constructing the FFN basis.
 wire,_,prior,_=source()
 assert wire==Path('results/channel_odd_packet/static.bin').read_bytes()
 with safe_open(str(src),framework='numpy') as file:
  for i in reversed(range(12)):
   def w(name,l=i):return file.get_tensor('encoder.layer.'+str(l)+'.'+name).astype('d')
   g=w('attention.output.LayerNorm.weight')
   ga=w('output.LayerNorm.weight')
   b=w('attention.output.LayerNorm.bias')
   U=w('intermediate.dense.weight');V=w('output.dense.weight')
   A=I+w('attention.output.dense.weight')@w('attention.self.value.weight')
   prev=w('output.LayerNorm.weight',i-1) if i else np.ones(D)
   mu=U@b+w('intermediate.dense.bias')
   v=1.+np.square((U*g)@C).sum(1)
   t=mu/np.sqrt(v)
   slope=ndtr(t)+mu*np.exp(-.5*t*t)/np.sqrt(2*np.pi)/v**1.5
   FF=I+.5*V@U
   GG=I+(V*slope)@U
   for f in FAMILY:
    layer=(ga[:,None]*C)@(GG if f=='gaussian' else FF)@(g[:,None]*C)
    if f!='ffn':layer=layer@A
    M[f]=M[f]@layer
    T=(M[f]*prev)@C
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    K=T@T.T
    assert np.isfinite(K).all() and np.allclose(np.diag(K),1.)
    items[f].append(K)
   print('Frozen suffix',12-i,flush=True)
 archive={'prior':prior}
 for f in FAMILY:
  for d in DEPTH:
   g=np.mean(items[f],axis=0) if d=='mix' else items[f][d-1]
   archive[f+'_'+str(d)]=np.frombuffer(encode(g,'f16'),dtype='u1')
 save(OUT/'sources.npz',**archive)
def task(l,methods,group):
 src=PACKETS/(l+'_main.npz')
 H=read_packet(src);y=frames(H,False)[0]['moment3']
 with np.load(OUT/'sources.npz') as z:
  x=z['prior'];arch={k:decode(z[k].tobytes(),'f16') for k in set(methods.values())}
 pred={};diag={}
 for tag,k in methods.items():
  s=Solver(arch[k],H)
  pred[tag]=result(s,None if tag=='plain' else x,y)
  diag[tag]=graph_accept(s.A,s.B,pred[tag])
 with np.load(src) as z:p=z['permutation']
 with np.load('results/channel_odd_packet/'+l+'.npz') as z:
  assert np.array_equal(p,z['permutation'])
  pred['branch']=z['proxy'];pred['uniform12']=z['hybrid_graph']
 save(OUT/f'{group}_{l}.npz',permutation=p,**{m:q.astype('int16') for m,q in pred.items()})
 records=[]
 for tag,q in pred.items():
  hits=int((p[q]==np.arange(D)).sum())
  ok,fit=diag.get(tag,('',''))
  records.append(dict(language=l,group=group,method=tag,hits=hits,channels=D,perfect=int(hits==D),accepted=int(ok) if ok!='' else '',score=fit))
 print(group,l,[(r['method'],r['hits']) for r in records],flush=True)
 return records
def run():
 if not (OUT/'sources.npz').exists():build()
 methods={k:k for f in FAMILY for d in DEPTH for k in [f+'_'+str(d)]}
 rows=sum([task(l,methods,'dev') for l in DEV],[])
 hits=lambda k:sum(r['hits'] for r in rows if r['method']==k)
 best=max(methods,key=hits)
 passed=hits(best)>=154 and hits(best)>hits('branch')
 selection=dict(method=best,hits=hits(best),branch=hits('branch'),passed=passed)
 print(selection,flush=True)
 (OUT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
 if passed:
  for l in sorted(set(LANGUAGES)-set(DEV)):
   rows+=task(l,{best:best,'plain':best},'short' if l=='tha' else 'test')
 with (OUT.parent/'channel_weightgraph_rows.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
