"""Fixed ridge sensitivity and a separate, sample-count-informed OAS control."""
from channel_select import *
from channel_precision import partial,EXTRA
from collections import defaultdict
GRID=(.03,.075,.15,.3,.6,1.2,2.,4.)
FAMILY=('residual','partial')
G_COND=('full','strict','small')
GDIR=Path('results/channel_grid');GDIR.mkdir(exist_ok=True,parents=True)
def oas(K,n):
 # Same simplified OAS expression as sklearn, on standardized features.
 M=K.astype('d')
 mu=np.trace(M)/len(M)
 a=np.mean(M*M);den=(n+1)*(a-mu**2/len(M))
 shrink=min((a+mu**2)/den,1.) if den>0 else 1.
 assert 0<shrink<1.
 return float(mu*shrink/(1.-shrink))
def kernel_bank(K,reg):
 # Off-diagonal entries are proportional before diagonal normalization.
 I=np.eye(len(K))
 Q=c.cho_solve(c.cho_factor(K+reg*I),I)
 sd=Q.diagonal()**.5
 V=-Q/sd[None,:]/sd[:,None];np.fill_diagonal(V,1)
 R=I-reg*Q
 t=np.sqrt(np.diag(R).clip(min=1.e-6))
 R=(R/t[None,:]/t[:,None]).clip(-1,1)
 return {'residual':R.astype('f'),'partial':V.astype('f')}
def run(e,l,r):
 path=GDIR/f'{l}_{r}.npz'
 if path.exists():return
 start=time.process_time();z,X,U=load(e,l,r)
 K,H=c.corr(X),c.corr(U)
 a=[c.standardize(x) for x in c.channels(K)]
 b=[c.standardize(x) for x in c.channels(H)]
 data={k:z[k] for k in ('training','calibration','permutation')}
 maps={};fit={};settings={}
 for lam in GRID+('oas',):
  L,W=(lam,lam) if lam!='oas' else (oas(K,len(X)),oas(H,len(U)))
  settings[str(lam)]=[L,W]
  A=kernel_bank(K,L);B=kernel_bank(H,W)
  for m in FAMILY:
   if lam in (.15,2.0):
    if m=='partial':
     ref=EXTRA if lam==.15 else SAVER
     with np.load(ref/path.name) as f:pi=f['map_partial_fine' if lam==.15 else 'map_partial']
     assert np.array_equal(partial(K,L),A[m]) and np.array_equal(partial(H,W),B[m])
    else:
     pi=z['map_fine' if lam==.15 else 'map_mid']
     for G,computed in [(K,A[m]),(H,B[m])]:assert np.array_equal(list(c.channels(G,(lam,)))[1],computed)
    if l=='de':assert np.array_equal(pi,single(A[m],B[m]))
   else:pi=single(A[m],B[m])
   maps[m,lam]=pi
   fit[m,lam]=float(np.mean([np.sum(G*J[np.ix_(pi,pi)],dtype='d')/len(G) for G,J in zip(a,b)]))
 for m in FAMILY:
  selected=max(GRID,key=lambda lam:fit[m,lam])
  maps[m,'selected']=maps[m,selected];fit[m,'selected']=fit[m,selected]
  data['choice_'+m]=selected
 rows=[]
 for (m,lam),pi in maps.items():
  hits=int(sum(z['permutation'][pi]==np.arange(D)))
  tag=m+'_'+str(lam)
  data['map_'+tag]=pi.astype('int16')
  rows.append(dict(language=l,condition=r,family=m,reg=str(lam),source_reg=settings[str(lam)][0] if lam!='selected' else data['choice_'+m],target_reg=settings[str(lam)][1] if lam!='selected' else data['choice_'+m],fit=fit[m,lam],channels=D,hits=hits))
 data['rows']=json.dumps(rows)
 np.savez_compressed(path,**data)
 print(l,r,round(time.process_time()-start,1),[q['hits'] for q in rows],flush=True)
def report():
 rows=[];groups=defaultdict(list)
 for r in G_COND:
  for l in LANGS:
   path=GDIR/f'{l}_{r}.npz'
   if not path.exists():continue
   with np.load(path) as f:z=dict(f)
   assert not set(z['training'])&set(z['calibration'])
   table=json.loads(str(z['rows']))
   assert len(table)==2*(len(GRID)+2)
   for q in table:
    m=q['family'];reg=q['reg']
    pi=z['map_'+m+'_'+reg]
    assert np.array_equal(np.sort(pi),np.arange(D))
    assert q['hits']==sum(z['permutation'][pi]==np.arange(D))
    if reg=='selected':
     candidates=[x for x in table if x['family']==m and x['reg'] not in ('oas','selected')]
     item=max(candidates,key=lambda x:x['fit'])
     assert item['hits']==q['hits'] and item['reg']==str(z['choice_'+m])
    groups[r,m,reg].append(q['hits'])
   rows.extend(table)
 summary=[]
 for (r,m,reg),v in groups.items():
  summary.append(dict(condition=r,family=m,reg=reg,languages=len(v),hits=sum(v),channels=D*len(v),fraction=np.mean(v)/D,perfect=sum(x==D for x in v)))
 for r in G_COND:
  for m in FAMILY:
   print(r,m,{z['reg']:(round(100*z['fraction'],2),z['perfect']) for z in summary if z['condition']==r and z['family']==m},flush=True)
 dump('channel_grid_rows',rows);dump('channel_grid_summary',summary)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   for r in G_COND:
    for l in LANGS:
     if flags and l not in flags:continue
     run(e,l,r)
 report()
