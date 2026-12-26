"""Channels only. Nine deterministic subsets and fresh orders, local and iterative controls."""
from channels import *
from channel_select import CANDIDATES
from summarize import dump
from collections import defaultdict
FOLDER=Path('results/channel_scale');FOLDER.mkdir(exist_ok=True,parents=True)
def subsets():
 groups=np.arange(1536).reshape(3,512)
 out=list(groups)+list(np.arange(1536).reshape(2,768))
 out.extend(np.concatenate([groups[j] for j in g]) for g in ((0,1),(0,2),(1,2)))
 out.append(np.arange(1536))
 assert all(len(set(a)&set(b))==512 for i,a in enumerate(out[5:8]) for b in out[5+i+1:8])
 return out
def caches(K):
 return list(c.channels(K))
def solve(K,H,src):
 dst=caches(H)
 a=[c.standardize(x) for x in src];b=[c.standardize(x) for x in dst]
 s=c.seeds(src,dst);s.append(c.unit(sum(s)));maps={};fit={}
 for j,key in enumerate(('raw','mid','fine','coarse')):
  v=s[j];p=c.sink(v)
  maps['local_'+key]=c.mapping(p)
  for step in range(20):
   if j==3:q=0 if step<4 else 1 if step<10 else 2
   else:q=j
   u=c.normscore(a[q]@p@b[q].T)
   p=c.sink((u+.42*v)*min(4,2+step*.5))
  m=c.mapping(p);maps[key]=m
  fit[key]=float(np.mean([np.sum(x*y[np.ix_(m,m)],dtype='d')/D for x,y in zip(a,b)]))
 maps['degree']=linear_sum_assignment(cdist(np.sort(K,1),np.sort(H,1),'sqeuclidean'))[1]
 maps['selected']=maps[max(CANDIDATES,key=fit.get)]
 return maps,fit
def one(e,l,X,K,src):
 ids=e['en_dose_ids'];cal=e[l+'_train_ids']
 assert len(set(ids))==len(set(cal))==1536 and not np.isin(ids,cal).any()
 Y=e[l+'_train']
 for i,ix in enumerate(subsets()):
  stem=FOLDER/(l+'_'+str(i))
  if stem.with_suffix('.json').exists():continue
  start=time.process_time();seed=732914+97*LANGS.index(l)+i
  perm=np.random.default_rng(seed).permutation(D)
  V=Y[ix][:,perm].copy()
  H=c.corr(V)
  maps,fit=solve(K,H,src)
  if l=='de' and i==0:
   for m in CANDIDATES:
    pi=c.mapping(next(c.algo(K,H,m,20))[1])
    assert np.array_equal(pi,maps[m]),m
  k,v=next(marginals(X,V));assert k=='marginal'
  maps[k]=v
  out=dict(source=ids,target=cal[ix],permutation=perm)
  rows=[];hits={}
  for m,pi in maps.items():
   assert np.array_equal(np.sort(pi),np.arange(D))
   hits[m]=int((perm[pi]==np.arange(D)).sum())
   out['map_'+m]=pi.astype('int16')
   rows.append(dict(language=l,subset=i,size=len(ix),method=m,seed=seed,correct=hits[m],channels=D,fraction=hits[m]/D,selected=max(CANDIDATES,key=fit.get),fit=fit.get(m,None)))
  np.savez_compressed(stem.with_suffix('.npz'),**out)
  stem.with_suffix('.json').write_text(json.dumps(rows,indent=2))
  print(l,i,len(ix),round(time.process_time()-start,1),hits,flush=True)
def measure(flags):
 with np.load('../data/e5/massive_e5.npz') as e:
  X=e['en_dose'];K=c.corr(X)
  src=caches(K)
  for l in LANGS:
   if not flags or l in flags:one(e,l,X,K,src)
def aggregate():
 total=[];audit=[];bylang=[]
 for l in LANGS:
  source=None;orig=None
  for i,ix in enumerate(subsets()):
   stem=FOLDER/(l+'_'+str(i))
   if not stem.with_suffix('.json').exists():continue
   with np.load(stem.with_suffix('.npz')) as file:d=dict(file)
   z=json.loads(stem.with_suffix('.json').read_text())
   assert not set(d['source'])&set(d['target'])
   if source is None:
    with np.load(DEST/(l+'_full.npz')) as base:source=base['training'];cal=base['calibration']
   assert np.array_equal(source,d['source']) and np.array_equal(cal[ix],d['target'])
   perm=d['permutation']
   for r in z:
    m=r['method'];pi=d['map_'+m];actual=perm[pi]
    assert np.array_equal(np.sort(actual),np.arange(D))
    assert int(sum(actual==np.arange(D)))==r['correct']
    if i in (0,8) and m in CANDIDATES:
     with np.load(DEST/(l+('_small' if i==0 else '_full')+'.npz')) as old:
      assert np.array_equal(old['calibration'],d['target'])
      ref=old['permutation'][old['map_'+m]]
     audit.append(dict(language=l,size=r['size'],method=m,reference=int(sum(ref==np.arange(D))),repetition=r['correct'],same=int(sum(actual==ref)),channels=D))
   total.extend(z)
 dump('channel_scale_rows',total)
 dump('channel_scale_replay',audit)
 agg=[]
 for n in (512,768,1024,1536):
  for m in sorted(set(r['method'] for r in total)):
   g=[x for x in total if x['size']==n and x['method']==m]
   if not g:continue
   groups=defaultdict(list)
   for x in g:groups[x['language']].append(x)
   assert all(len(rows)=={512:3,768:2,1024:3,1536:1}[n] for rows in groups.values())
   for l,ls in groups.items():
    bylang.append(dict(language=l,size=n,method=m,repeats=len(ls),correct=sum(x['correct'] for x in ls),channels=len(ls)*D,perfect=sum(x['correct']==D for x in ls)))
   matches=sum(x['correct'] for x in g)
   items=dict(size=n,method=m,languages=len(groups),runs=len(g),correct=matches,channels=D*len(g),fraction=matches/(D*len(g)),perfect=sum(x['correct']==D for x in g),all_runs_perfect=sum(all(z['correct']==D for z in v) for v in groups.values()),at_least_one_perfect=sum(any(z['correct']==D for z in v) for v in groups.values()))
   agg.append(items)
  print(n,{x['method']:(round(100*x['fraction'],2),x['perfect'],x['runs']) for x in agg if x['size']==n},flush=True)
 dump('channel_scale_summary',agg);dump('channel_scale_by_language',bylang)
if __name__=='__main__':
 flags=sys.argv[1:]
 if 'aggregate' not in flags:measure(flags)
 aggregate()
