"""Verify retained branch projections and report cancellation, scaling and paired changes."""
from pathlib import Path
import numpy as np
import csv
ROOT=Path(__file__).resolve().parent/'results'
def write(name,items):
 with (ROOT/('channel_branch_'+name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def ratio(a,b):return a/np.maximum(b,1e-26)
def corr(x,y):
 a=x-x.mean(0);b=y-y.mean(0)
 return ratio((a*b).mean(0),a.std(0)*b.std(0))
def run():
 rows=[];scale=[];abl=[];summary=[]
 for l in ['en','ko','ell']:
  with np.load(ROOT/f'channel_branch/{l}.npz') as raw:z={k:v.astype('d') for k,v in raw.items()}
  assert len(z['idx'])==len(set(z['idx']))==512 and z['reference_error']<5e-5 and z['identity_error']<1.e-8
  assert np.array_equal(z['scales'],np.array([0.,.5,.9,1.,1.1,1.5,2.]))
  r,g,b,raw_r,raw_g=[z[k] for k in ('r','g','b','raw_r','raw_g')]
  assert all(t.shape==(512,384) for t in (r,g,b,raw_r,raw_g))
  base=z['scaled'][3]
  assert np.allclose(r+g+b,base,rtol=3.e-6,atol=2.e-5)
  rr,gg,bb,rg=r.var(0),g.var(0),b.var(0),(r+g).var(0)
  vectors=dict(source_variance=z['eigenvalues'],effective_norm=z['a_norm'],final=base.var(0),residual=rr,ffn=gg,bias=bb,combined=rg,cancellation=ratio(rg,rr+gg),cancellation_bias=ratio(base.var(0),rr+gg+bb),correlation=corr(r,g),raw_cancellation=ratio((raw_r+raw_g).var(0),raw_r.var(0)+raw_g.var(0)),raw_correlation=corr(raw_r,raw_g))
  for j in range(384):
   row=dict(language=l,axis=j+1,**{k:v[j] for k,v in vectors.items()})
   rows.append(row)
   if j<4:summary.append(dict(row))
  summary.append(dict(language=l,axis='median4_384',**{k:np.median(v[3:]) for k,v in vectors.items()}))
  for s,P in zip(z['scales'],z['scaled']):
   var=P.var(0);change=ratio(var,vectors['final'])
   for j in range(384):scale.append(dict(language=l,scale=s,axis=j+1,variance=var[j],multiple=change[j]))
  assert z['proj'].shape==(2,9,512)
  for i,j in enumerate((2,3)):
   assert np.allclose(z['delta'][i],z['delta'][i,0],atol=1.e-9,rtol=0.)
   for trial in range(9):
    var=z['proj'][i,trial].var()
    item=dict(language=l,axis=j,trial=trial,kind='orthogonal' if trial else 'remove',variance=var,baseline=vectors['final'][j-1],multiple=var/vectors['final'][j-1],delta=z['delta'][i,trial],output_rms=z['rms'][i,trial])
    abl.append(item)
   print(l,j,'source/reference error',z['reference_error'],z['identity_error'],'cancel',vectors['cancellation'][j-1],'effect',round(abl[-9]['multiple'],2),'orthogonal',round(max(q['multiple'] for q in abl[-8:]),2),flush=True)
 assert len(rows)==3*384 and len(scale)==3*7*384 and len(abl)==3*9*2
 write('rows',rows);write('summary',summary);write('scales',scale);write('changes',abl)
 print('Checked 3 cohorts of 512, seven gains and 54 interventions.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
