"""Crossed priors and iterations on exactly the measured calibration curve."""
from channel_scale import *
from channel_edge_dev import Bank
QDIR=Path('results/channel_joint');QDIR.mkdir(exist_ok=True,parents=True)
def additional(bank):
 out={}
 P0=c.sink(bank.v)
 for name,seq in [('common_raw',[0]*20),('common_mid',[1]*60),('common_fine',[2]*20),('coarse60',[0]*12+[1]*18+[2]*30)]:
  P=P0.copy()
  for i,q in enumerate(seq):
   U=c.normscore(bank.A[q]@P@bank.B[q].T)
   P=c.sink((U+.42*bank.v)*min(4,2+i*.5))
   if name=='common_mid' and i==19:out[name]=c.mapping(P)
  out[name+'60' if name=='common_mid' else name]=c.mapping(P)
 out['joint']=bank.final('joint')
 return out
def one_case(e,l,i,indices,K,Y):
 f=QDIR/f'{l}_{i}.npz'
 if f.exists():return
 start=time.process_time()
 with np.load(FOLDER/f.name) as src:
  cal=src['target'];training=src['source'];perm=src['permutation']
  assert np.array_equal(e[l+'_train_ids'][indices],cal) and np.array_equal(e['en_dose_ids'],training)
  assert not set(cal)&set(training)
  H=c.corr(Y[indices][:,perm].copy())
  bank=Bank(K,H)
  assert np.array_equal(c.mapping(c.sink(bank.v)),src['map_local_coarse'])
  more=additional(bank)
  if l=='de' and i==0:assert np.array_equal(more['common_mid'],bank.final('common_mid'))
 data=dict(source=training,target=cal,permutation=perm)
 hits={}
 for name,pi in more.items():
  assert np.array_equal(np.sort(pi),np.arange(D))
  data['map_'+name]=pi.astype('int16');hits[name]=int(sum(perm[pi]==np.arange(D)))
 np.savez_compressed(f,**data)
 print(l,i,len(indices),round(time.process_time()-start,1),hits,flush=True)
def report():
 rows=[];g=defaultdict(list)
 for l in LANGS:
  for i,ix in enumerate(subsets()):
   fn=f'{l}_{i}.npz'
   if not (QDIR/fn).exists():continue
   with np.load(QDIR/fn) as f:d=dict(f)
   with np.load(FOLDER/fn) as f:
    for key in ('permutation','source','target'):assert np.array_equal(d[key],f[key])
    for key in f.files:
     if key.startswith('map_'):assert key not in d;d[key]=f[key]
   for tag in [z[4:] for z in d if z.startswith('map_')]:
    pi=d['map_'+tag]
    assert np.array_equal(np.sort(pi),np.arange(D))
    hits=int(sum(d['permutation'][pi]==np.arange(D)))
    rows.append(dict(language=l,subset=i,size=len(ix),method=tag,hits=hits,channels=D))
    g['all',len(ix),tag].append(hits)
    if i not in (0,8):g['new',len(ix),tag].append(hits)
 dump('channel_joint_rows',rows)
 summary=[]
 for (scope,n,m),hits in g.items():
  r=dict(scope=scope,size=n,method=m,runs=len(hits),hits=sum(hits),channels=D*len(hits),fraction=np.mean(hits)/D,perfect=sum(x==D for x in hits))
  summary.append(r)
 dump('channel_joint_summary',summary)
 for scope in ('all','new'):
  for n in (512,768,1024,1536):
   print(scope,n,{r['method']:(round(100*r['fraction'],2),r['perfect'],r['runs']) for r in summary if r['scope']==scope and r['size']==n},flush=True)
if __name__=='__main__':
 if 'aggregate' not in sys.argv:
  with np.load('../data/e5/massive_e5.npz') as e:
   K=c.corr(e['en_dose'])
   for lang in LANGS:
    Y=e[lang+'_train']
    for i,ix in enumerate(subsets()):one_case(e,lang,i,ix,K,Y)
 report()
