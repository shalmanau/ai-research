"""Audit map export and local swap outcomes, checking explicit dense embedding layers."""
import numpy as np
from pathlib import Path
import sys,time,hashlib
from frame_transfer import GROUPS,ROOT as OLD,load,members
from frame_orient import ROOT as PRIOR
from frame_repair import ROOT,CheckLayer,calibrate
from verify_frame import eq,close,write,grouped
from verify_frame_orient import classify,dense_operations

def unpack(packet,n):
 assert packet.dtype=='u1' and packet.shape==(4*n,)
 code=np.frombuffer(packet.tobytes()[:2*n],dtype='<i2').astype('i8')
 g=np.frombuffer(packet.tobytes()[2*n:],dtype='<f2').astype('d')
 assert np.isfinite(g).all() and g.min()>0
 eq(np.sort(abs(code)),np.arange(1,n+1))
 return abs(code)-1,np.sign(code),g
def dense_ops(d):
 W,F=dense_operations(d,'spaced')
 # Cancel the input sign pattern to obtain the independent second direct DCT.
 W2=W*np.random.default_rng(608141).choice([-1.,1.],size=d)
 W2*=np.random.default_rng(810121).choice([-1.,1.],size=d)
 return W,W2,F
def check_dense(q,ops,x,y,p,s,g,mixed):
 W,W2,F=ops
 ids=np.linspace(0,len(y)-1,64,dtype=int)
 inp=np.vstack([x[:128],y[ids]])
 v=inp@W.T;z=v+.5*abs(v)
 if mixed:z=z@W2.T
 obs=((z@F.T).astype('f')[:,p]*(s*g)).astype('f2')
 for key,err in [('data','delta'),('before','initial_delta')]:
  j,r,h=unpack(q[key],len(p))
  v=(obs[:,j]*(r/h))@F
  if mixed:v=v@W2
  out=np.where(v>=0,v/1.5,v/.5)@W
  out/=np.linalg.norm(out,axis=1)[:,None]
  close(np.linalg.norm(out[128:]-inp[128:],axis=1),q[err][ids],4.e-7)
def receipt(q,base,tag,name,i,replay=False):
 d=int(base['dimension']);n=d+2
 seed=(361817 if i<3 else 779381)+149*GROUPS.index(tag)+18031*(i%3)
 eq(q['tag'],tag);eq(q['seed'],seed);eq(q['trial'],i);eq(q['name'],name)
 r=np.random.default_rng(seed)
 p=r.permutation(n);s=r.choice([-1,1],size=n);g=np.exp(r.uniform(-2,2,size=n))
 j0,s0,g0=unpack(q['before'],n);j1,s1,g1=unpack(q['data'],n)
 assert q['packet'].dtype=='u1' and q['packet'].shape==(4*n,)
 assert q['delta'].shape==q['initial_delta'].shape==(len(base['queries']),)
 eq(q['fixed_pred'].shape,base['base_pred'].shape)
 if name=='plain':
  z=load(PRIOR/f'{tag}_spaced_0.npz')
  eq(q['packet'],z['packet']);eq(j0,z['order']);eq(s0,z['sign']*z['orientation'])
  eq(g0,z['gain'].astype('f2').astype('d'))
 if replay:
  op,x,y=replay
  layer=CheckLayer(d,name=='mixed')
  reference=calibrate(layer,(layer.encode(x).astype('f')[:,p]*(g*s)).astype('f2'))
  for k,v in reference.items():
   if np.asarray(v).dtype.kind=='f':close(v,q[k])
   else:eq(v,q[k])
  check_dense(q,op,x,y,p,s,g,name=='mixed')
 def ordered(j):return p[j]==np.arange(n)
 def exact(j,r):return ordered(j)&(r==s[j])
 prev=exact(j0,s0);now=exact(j1,s1)
 trace=q['trace']
 assert trace.shape[1]==8 and len(trace)==min(96,int((q['angular']<.8).sum()))
 assert np.all(np.diff(trace[:,2])>=0)
 order=j0.copy();current=q['initial_spread']
 good=bad=neutral=0
 def better(a,b):return (a<b).all() and a.prod()<(.98**2)*b.prod()
 for row in trace:
  a,b=row[:2].astype(int)
  old,new=row[3:5],row[5:7]
  close(old,current);eq(row[-1],better(new,old))
  if row[-1]:
   score=int(ordered(order).sum())
   order[a],order[b]=order[b],order[a]
   delta=int(ordered(order).sum())-score
   good+=int(delta>0);bad+=int(delta<0);neutral+=int(delta==0)
   current=new
 eq(order,j1);close(current,q['spread'])
 accept=(current<.0003).all() and (q['opposite']>4*current).all()
 eq(accept,q['accepted']);eq(q['undo'],better(current,q['forced']))
 a,b=q['forced_id']
 assert a!=b and 0<=a<n and 0<=b<n
 rel=abs(g1/(g[j1]/np.exp(np.log(g).mean()))-1.)
 record=dict(tag=tag,cohort='e5' if tag.startswith('e5-') else tag,arm=name,trial=i,extra=int(i>=3),width=n,
             seed=seed,payload_bytes=4*n,payload_sha256=hashlib.sha256(q['data'].tobytes()).hexdigest(),
             order_only=int(ordered(j1).sum()),signed=int(now.sum()),perfect=int(now.all()),bit_ok=int(q['orientation']==s[0]),
             initial_signed=int(prev.sum()),initial_perfect=int(prev.all()),initial_order=int(ordered(j0).sum()),
             fixed=int((now&~prev).sum()),broken=int((~now&prev).sum()),good_steps=int(good),bad_steps=int(bad),neutral_steps=int(neutral),
             swaps=len(trace),accepted=int(accept),false_accept=int(accept and not now.all()),false_reject=int(not accept and now.all()),
             detected=int(q['undo']),forced_was_correct=int(now[[a,b]].all()),
             forced_change=float(np.sqrt((q['forced']/current).prod())),gain_max=float(rel.max()),gain_mean=float(rel.mean()),
             gain_median=float(np.median(rel)),cv_max=float(current.max()),wrong_cv_min=float(q['opposite'].min()),
             l2_median=float(np.median(q['delta'])),l2_max=float(q['delta'].max()),
             initial_l2_median=float(np.median(q['initial_delta'])),initial_l2_max=float(q['initial_delta'].max()))
 return record
def summaries(rows,metrics):
 stats=[];tasks=[]
 for (arm,cohort,extra),q in grouped(rows,['arm','cohort','extra']):
  r={'arm':arm,'cohort':cohort,'extra':extra,'attempts':len(q)}
  for key in ('accepted','perfect','false_accept','false_reject','order_only','signed','initial_perfect','initial_signed','width','bit_ok',
               'fixed','broken','swaps','good_steps','bad_steps','neutral_steps','detected','forced_was_correct'):
   r[key]=sum(x[key] for x in q)
  for key in ('gain_max','l2_max','l2_median','initial_l2_max','cv_max'):r['worst_'+key]=max(x[key] for x in q)
  stats.append(r)
 keys=['arm','cohort','extra','task','subset']
 for g,q in grouped(metrics,keys):
  r=dict(zip(keys,g));r['maps']=len(q)
  for key in ('queries','correct','same','old_correct','same_as_original_fp32'):
   if key in q[0]:r[key]=sum(x[key] for x in q)
  tasks.append(r)
 return stats,tasks
def main():
 t=time.process_time();replay='--replay' in sys.argv
 tags=[k for k in sys.argv if k in GROUPS] or GROUPS
 tiny='--primary' in sys.argv
 rows=[];metrics=[];cache={}
 for tag in tags:
  b=load(ROOT/f'{tag}.npz');src=load(OLD/f'{tag}.npz')
  for key in b:eq(b[key],src[key])
  if replay:
   x,y,b2=members(tag)
   for key,item in b2.items():eq(b[key],item)
   d=int(b['dimension'])
   if d not in cache:cache[d]=dense_ops(d)
   context=(cache[d],x,y)
  else:context=None
  for i in range(1 if tiny else 5):
   for name in (['mixed'] if tiny or i else ['mixed','plain']):
    q=load(ROOT/f'{tag}_{name}_{i}.npz')
    r=receipt(q,b,tag,name,i,context);rows.append(r)
    metrics.extend(classify(r,q,b))
  print(tag,round(time.process_time()-t,1),flush=True)
 stats,tasks=summaries(rows,metrics)
 name='repair_primary_' if tiny or tags!=GROUPS else 'repair_'
 for path,items in [('receipts',rows),('metrics',metrics),('summary',stats),('tasks',tasks)]:write(name+path,items)
 for r in stats:
  if r['arm']=='mixed':print(r['cohort'],'holdout',r['extra'],'exact',r['perfect'],'of',r['attempts'],'signed',r['signed'],'of',r['width'],'bit',r['bit_ok'],'false accepts',r['false_accept'],flush=True)
 print('Checked',len(rows),'packets and',len(metrics),'quality scores.')
if __name__=='__main__':main()
