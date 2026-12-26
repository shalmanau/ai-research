"""Direct trigonometric DCT + explicit dense QR check of orientation and hidden labels."""
import numpy as np
from pathlib import Path
import sys,time,hashlib
from frame_transfer import GROUPS,ROOT as OLD,load,members
from frame_orient import ROOT,CONDITIONS,Reversible
from verify_frame import eq,close,write,grouped

def dense_operations(d,scheme):
 n=d+2
 r=np.random.Generator(np.random.PCG64(315971))
 if scheme=='jitter':
  angle=(np.arange(n)+r.uniform(-.35,.35,n))*np.pi/n
 else:
  m=n+int(round(n**.5));keep=np.ones(m,dtype='bool')
  keep[r.choice(m,size=m-n,replace=False)]=False
  angle=np.arange(m)[keep]*np.pi/m
 A=np.array([np.cos(angle),np.sin(angle)]).T
 F=np.linalg.qr(A,mode='complete')[0][:,2:]
 idx=np.arange(d,dtype='d')
 W=np.cos((idx+.5)[None,:]*(np.pi/d*idx)[:,None])*(2/d)**.5
 W[0]/=np.sqrt(2)
 W*=np.random.default_rng(608141).choice([-1.,1.],size=d)
 close(F.T@F,np.eye(d),1.e-11);close(W.T@W,np.eye(d),1.e-11)
 return W,F
def replay_dense(q,ops,x,y,p,s,g,alpha):
 # Raw observations from 64 fixed calibration and 64 evenly spaced query records.
 W,F=ops
 select=np.linspace(0,len(y)-1,64,dtype=int)
 inp=np.vstack([x[:64],y[select]])
 v=inp@W.T;z=(v+alpha*abs(v))@F.T
 obs=(z.astype('f')[:,p]*(s*g)).astype('f2')
 a=obs[:,q['order']].astype('d')*(q['sign']/q['gain'])
 v=a@F
 pre=[np.where(a>=0,a/(1+alpha),a/(1-alpha)) for a in (v,-v)]
 norms=np.asarray([np.sqrt((z[:64]**2).sum(1)) for z in pre])
 close(norms,q['norms'],1.e-8)
 sd=norms.std(axis=1)/norms.mean(axis=1)
 close(sd,q['dispersion'],1.e-8)
 i=0 if sd[0]<=sd[1] else 1
 eq(1-2*i,q['orientation'])
 scale=np.median(norms[i]);close(scale,q['scale'],1.e-8)
 pred=pre[i][64:]@W
 sizes=np.linalg.norm(pred,axis=1)
 close(abs(sizes/scale-1),q['magnitude_error'][select],3.e-7)
 out=pred/sizes[:,None]
 close(np.linalg.norm(out-inp[64:],axis=1),q['delta'][select],3.e-7)
 close(np.linalg.norm(out*(1-2*i)*s[0]-inp[64:],axis=1),q['exact_bit_delta'][select],3.e-7)
def receipt(q,base,tag,name,i,replay=False):
 d=int(base['dimension']);n=d+2
 args=CONDITIONS[name]
 seed=(361817 if i<3 else 513761)+149*GROUPS.index(tag)+18031*(i%3)
 eq(q['tag'],tag);eq(q['seed'],seed);eq(q['trial'],i);eq(q['name'],name)
 r=np.random.default_rng(seed)
 p=r.permutation(n);s=r.choice([-1,1],size=n);g=np.exp(r.uniform(-2,2,size=n))
 u=q['packet'];j=q['order'];bit=int(q['orientation'])
 assert u.dtype=='u1' and u.shape==(4*n,) and q['eigen'].shape==(5,)
 eq(np.sort(j),np.arange(n));eq(np.abs(q['sign']),np.ones(n))
 assert bit in (1,-1) and q['sign'][np.argmin(j)]==1
 eq(q['fixed_pred'].shape,base['base_pred'].shape)
 for k in ('delta','magnitude_error','exact_bit_delta'):
  assert q[k].shape==(len(base['queries']),) and np.all(q[k]>=0) and np.isfinite(q[k]).all()
 if name=='both':
  z=load(OLD/f'{tag}_reversible_0.npz')
  eq(u,z['packet']);eq(q['order'],z['order']);eq(q['sign'],z['sign']);close(q['gain'],z['gain'])
  eq(z['fixed_delta'],q['exact_bit_delta'])
 if replay:
  ans,gap,res=Reversible(d,*args).recover(u.tobytes())
  eq(ans.order,q['order']);eq(ans.sign,q['sign']);eq(ans.initial,q['initial'])
  close(ans.relative_gain,q['gain']);close(ans.discrepancy,q['cost'])
  close(gap,q['gap']);close(res,q['residual'])
  op,x,y=replay
  replay_dense(q,op,x,y,p,s,g,args[1])
 disp=q['dispersion'];ratio=disp.min()/disp.max();err=q['residual'].max()/q['gap']
 eq(q['alerts'],[q['cost']>=1e-6,err>=.5,ratio>.25])
 accepted=not q['alerts'].any();ordered=p[j]==np.arange(n)
 signed=(s[j]==bit*q['sign'])&ordered;anchored=(s[j]==s[0]*q['sign'])&ordered
 scale=np.exp(np.log(g).mean())
 rel=abs(q['gain']/(g[j]/scale)-1)
 record=dict(tag=tag,cohort='e5' if tag.startswith('e5-') else tag,arm=name,trial=i,extra=int(i>=3),width=n,
             seed=seed,payload_bytes=4*n,payload_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
             order_only=int(ordered.sum()),signed=int(signed.sum()),anchored=int(anchored.sum()),perfect=int(signed.all()),
             bit_ok=int(bit==s[0]),accepted=int(accepted),false_accept=int(accepted and not signed.all()),
             false_reject=int(not accepted and signed.all()),scale_error=float(abs(q['scale']/scale-1)),
             gain_max=float(rel.max()),gain_mean=float(rel.mean()),gain_median=float(np.median(rel)),cost=float(q['cost']),
             angular_ratio=float(err),angular_gap=float(q['gap']),spread_ratio=float(ratio),correct_cv=float(disp[0 if s[0]==1 else 1]),
             opposite_cv=float(disp[0 if s[0]==-1 else 1]),l2_median=float(np.median(q['delta'])),l2_max=float(q['delta'].max()),
             magnitude_max=float(q['magnitude_error'].max()),eigen_after=float(q['eigen'][2]))
 return record
def classify(r,q,b):
 e5='gold' in b
 if e5:panels={'full':np.ones_like(b['fresh']),'fresh':b['fresh']}
 else:panels={'full':np.ones_like(b['bank_overlap']),'fresh':~(b['overlap'][256:]|b['bank_overlap'])}
 old=np.atleast_2d(b['base_pred'])
 targets=np.atleast_2d(b.get('gold',b['base_pred']));pred=np.atleast_2d(q['fixed_pred'])
 for i,name in enumerate(['topic','intent'] if e5 else ['nn']):
  for subset,f in panels.items():
   row={k:r[k] for k in ('tag','cohort','arm','trial','extra')}
   row.update(task=name,subset=subset,queries=int(f.sum()),correct=int((pred[i,f]==targets[i,f]).sum()),
              same=int((pred[i,f]==old[i,f]).sum()),old_correct=int((old[i,f]==targets[i,f]).sum()))
   if e5:row['same_as_original_fp32']=int((pred[i,f]==b['exact_old'][i,f]).sum())
   yield row
def summaries(rows,metrics):
 stats=[];tasks=[]
 for (arm,cohort,extra),q in grouped(rows,['arm','cohort','extra']):
  r={'arm':arm,'cohort':cohort,'extra':extra,'attempts':len(q)}
  for key in ('accepted','perfect','false_accept','false_reject','order_only','signed','anchored','width','bit_ok'):r[key]=sum(x[key] for x in q)
  for key in ('gain_max','l2_max','l2_median','magnitude_max','angular_ratio','spread_ratio','scale_error','cost'):
   r['worst_'+key]=max(x[key] for x in q)
  stats.append(r)
 keys=['arm','cohort','extra','task','subset']
 for g,q in grouped(metrics,keys):
  r=dict(zip(keys,g));r['maps']=len(q)
  for key in ('queries','correct','same','old_correct','same_as_original_fp32'):
   if key in q[0]:r[key]=sum(x[key] for x in q)
  tasks.append(r)
 return stats,tasks
def counterexample():
 # Four unit rows with constant positive energy 1/2, in the signed DCT coordinates.
 u=np.eye(4);v=(u-np.roll(u,1,axis=0))/np.sqrt(2)
 a=.5;t=v+a*abs(v);r=(1+a)/(1-a)
 wrong=np.where(-t>=0,-t/(1+a),-t/(1-a))
 close(np.linalg.norm(wrong,axis=1),np.full(4,np.sqrt((r*r+1/r**2)/2)))
 assert np.linalg.norm(wrong,axis=1).std()==0
 print('Independent constant-positive-energy example. Wrong norm %.12f with zero spread.'%np.linalg.norm(wrong[0]))
def main():
 t=time.process_time();replay='--replay' in sys.argv
 tags=[k for k in sys.argv if k in GROUPS] or GROUPS
 tiny='--primary' in sys.argv
 rows=[];metrics=[];cache={}
 counterexample()
 for tag in tags:
  b=load(ROOT/f'{tag}.npz');src=load(OLD/f'{tag}.npz')
  for key in b:eq(b[key],src[key])
  if replay:
   x,y,b2=members(tag)
   for key,item in b2.items():eq(b[key],item)
  for i in range(1 if tiny else 5):
   for name in (['spaced'] if tiny or i else CONDITIONS):
    q=load(ROOT/f'{tag}_{name}_{i}.npz')
    if replay:
     key=(int(b['dimension']),CONDITIONS[name][0])
     if key not in cache:cache[key]=dense_operations(*key)
     context=(cache[key],x,y)
    else:context=None
    r=receipt(q,b,tag,name,i,context);rows.append(r)
    metrics.extend(classify(r,q,b))
  print(tag,round(time.process_time()-t,1),flush=True)
 stats,tasks=summaries(rows,metrics)
 name='orient_primary_' if tiny or tags!=GROUPS else 'orient_'
 for path,items in [('receipts',rows),('metrics',metrics),('summary',stats),('tasks',tasks)]:write(name+path,items)
 for r in stats:
  if r['arm']=='spaced':print(r['cohort'],'holdout',r['extra'],'exact',r['perfect'],'of',r['attempts'],'signed',r['signed'],'of',r['width'],'bit',r['bit_ok'],'false accepts',r['false_accept'],flush=True)
 print('Checked',len(rows),'packets and',len(metrics),'quality scores.')
if __name__=='__main__':main()
