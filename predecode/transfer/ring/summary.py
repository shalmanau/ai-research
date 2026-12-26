"""Recompute all metrics with paired bootstrap over independently held-out books."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np
from pathlib import Path
import json,csv,math,argparse,re
from collections import defaultdict
root=Path('results/ring')
def read(split):
 for f in sorted((root/'scores').glob('*_'+split+'.json')):
  z=json.loads(f.read_text());row=z['metrics'];m=np.load(f.with_suffix('.npz'))
  name=row['model'].split('_')[0]
  if '_long_' in row['model']:name+='Long'
  yield (name,row['train_seed'],row['updates']),m['metrics'],m['docs'],row
 for f in sorted(root.glob('count*_'+split+'.npz')):
  z=np.load(f)
  seed=int(f.name.split('_')[0][5:])
  for k in z.files:
   if k!='docs':yield ('ngram_'+k,seed,1000),z[k],z['docs'],{}
def records(split):
 data={}; labels={};report=[]
 for key,y,d,meta in read(split):
  if key in data:raise ValueError(key)
  assert len(d)==len(y) and y.shape[1:]==(64,2) and np.isfinite(y).all(),key
  if data:assert np.array_equal(d,docs)
  docs=d
  z=y.astype(float)*np.array([1/math.log(2),100.])
  bybook=np.stack([z[d==i].mean((0,1)) for i in np.unique(d)])
  data[key]=bybook
  row={'method':key[0],'seed':key[1],'steps':key[2],'documents':len(bybook),'positions':int(np.prod(y.shape[:-1])),'nats':y[:,:,0].mean(),'bpb':z[:,:,0].mean(),'acc':z[:,:,1].mean(),'bpb_inner':z[:,1:-1,0].mean(),'acc_inner':z[:,1:-1,1].mean()}
  for k in ('params','cpu_s','wall_s'):row[k]=meta.get(k,None)
  if meta.get("cpu_s"):row['positions_s']=row['positions']/row['cpu_s']
  report.append(row)
 return data,report
def write(rows,f):
 if not rows:return
 with f.open('w') as stream:
  fields=list(dict.fromkeys(k for r in rows for k in r))
  w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
  for row in rows:w.writerow(row)
def contrast(data,B=20000):
 tracks=defaultdict(list)
 for (model,seed,step),y in data.items():tracks[(model,step)].append(seed)
 rows=[];rng=np.random.default_rng(99809)
 for method,steps in sorted(tracks):
  others=sorted(set(tracks[method,steps])&set(tracks['binary',1000]))
  if not others:continue
  base=np.stack([data['binary',s,1000] for s in others])
  comp=np.stack([data[method,s,steps] for s in others])
  gap=(base-comp).mean(0)
  ix=rng.integers(len(gap),size=(B,len(gap)))
  u=gap[ix].mean(1)
  lo,hi=np.percentile(u,[2.5,97.5],axis=0)
  rows.append(dict(method=method,steps=steps,seeds=' '.join(map(str,others)),ndoc=len(gap),acc=comp[:,:,1].mean(),bpb=comp[:,:,0].mean(),delta_bpb=gap[:,0].mean(),low_bpb=lo[0],high_bpb=hi[0],delta_acc=gap[:,1].mean(),low_acc=lo[1],high_acc=hi[1],acc_books_favoring_binary=int((gap[:,1]>0).sum()),bpb_books_favoring_binary=int((gap[:,0]<0).sum())))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--split',default='test')
 a=p.parse_args()
 d,r=records(a.split)
 r.sort(key=lambda x:x['bpb'])
 write(r,root/(a.split+'_metrics.csv'))
 b=contrast(d);write(b,root/(a.split+'_contrasts.csv'))
 for row in r:print(row['method'],row['seed'],row['steps'],round(row['bpb'],5),round(row['acc'],3))
