"""Stress-test recovery by the weakest two-dimensional eigenspace of E5."""
from channel_domains import *
from weak_core import weak_maps,diagnostics
from channel_null import SAVE
from collections import defaultdict
OUT=Path('results/channel_replicate')
OUT.mkdir(exist_ok=True,parents=True)
GRP=('small','second','third')
SIZES=(352,384,400,448)
def cases(e,l,tat,dos):
 ids=e['en_dose_ids'];cal=e[l+'_train_ids'];test=e[l+'_test_ids']
 assert len(set(ids)|set(cal)|set(test))==1536*2+2974
 Y=e[l+'_train']
 s,a,query=source_test(l,ids,cal,test)
 overlaps=union_dupe(a,s)
 for j,r in enumerate(GRP):
  with np.load(SAVE/f'{l}_{r}.npz') as raw:
   p=raw['permutation']
   old=dict(mid=raw['map_mid'],weak2=raw['map_bottom2'])
   group=np.arange(512*j,512*j+512)
   assert np.array_equal(raw['target'],cal[group]) and np.array_equal(raw['source'],ids)
  if 'plain' in dos:yield 'plain',j,p,Y[group],cal[group],None,old
  keep=group[~overlaps[group]]
  assert len(keep)>448
  local=[[v[i] for i in keep] for v in a]
  assert not union_dupe(local,s).any()
  fresh=~(union_dupe(query,local)|union_dupe(query,s))
  if 'strict' in dos:yield 'strict',j,p,Y[keep],cal[keep],fresh,None
  if j==0 and 'size' in dos:
   for n in SIZES:yield str(n),j,p,Y[keep[:n]],cal[keep[:n]],None,None
 if l not in LANGMAP or 'domain' not in dos:return
 X,Z=load_tat(l,tat)
 parts,fresh,info=select(a,Z,s,query)
 with np.load(SAVE/f'{l}_small.npz') as raw:p=raw['permutation']
 ix=parts['matched'][:512];iy=parts['tat'][:512]
 assert len(ix)==len(iy)==512
 assert not overlaps[ix].any() and not union_dupe(Z,s)[iy].any()
 yield 'matched',0,p,Y[ix],cal[ix],fresh,None
 yield 'tat',0,p,X[iy],iy,fresh,None
def solve_one(e,l,r,j,p,Y,target,fresh,old):
 f=OUT/f'{l}_{r}_{j}.npz'
 if f.exists():return
 start=time.process_time()
 X=e['en_dose'];ids=e['en_dose_ids']
 K=c.corr(X);H=c.corr(Y[:,p].copy())
 meta={};rec=dict(source=ids,target=target,permutation=p)
 hits={};maps={}
 for precision in ('F32','F16') if not r.isdigit() else ('F32',):
  if old is not None and precision=='F32':
   solved=old
  else:
   a,b=(K,H) if precision=='F32' else (K.astype('e').astype('f'),H.astype('e').astype('f'))
   solved,aux=weak_maps(a,b,full=precision=='F32' and not r.isdigit())
   meta[precision]=diagnostics(aux,p)
  for m,pi in solved.items():
   code=precision+'_'+m;maps[code]=pi
   hits[code]=int(sum(p[pi]==np.arange(D)))
   rec['map_'+code]=pi.astype('int16')
 if fresh is not None:
  with np.load(DEST/f'{l}_small.npz') as orig:
   T=e[l+'_test']
   assert np.array_equal(orig['test'],e[l+'_test_ids'])
   rec.update({k:orig[k] for k in ('gold','original','test')})
   rec.update(fresh=fresh)
  obs=T[:,p].copy();memo={tuple(np.arange(D)):rec['original']}
  for key,order in maps.items():
   if 'weak2' not in key and (r=='strict' or 'mid' not in key):continue
   code=tuple(p[order])
   if hits[key]==D:assert np.array_equal(obs[:,order],T)
   if code not in memo:memo[code]=classify(obs[:,order].copy(),X,train_head()[0])
   rec['pred_'+key]=memo[code]
 rec['diagnostics']=json.dumps(meta)
 rec['condition']=r;rec['language']=l;rec['subset']=j
 np.savez_compressed(f,**rec)
 print(l,r,j,len(Y),round(time.process_time()-start,1),hits,flush=True)
def aggregate():
 rows=[];summary=[];tests=[];tsummary=[];g=defaultdict(list);by_task=defaultdict(list);subsets=defaultdict(list)
 for f in sorted(OUT.glob('*.npz')):
  with np.load(f) as z:bank=dict(z)
  l=str(bank['language']);r=str(bank['condition']);j=int(bank['subset'])
  p=bank['permutation'];n=len(bank['target']);meta=json.loads(str(bank['diagnostics']))
  if r!='tat':assert not set(bank['source'])&set(bank['target'])
  if r=='strict':subsets[l].append(set(bank['target']))
  for method in sorted(x[4:] for x in bank if x.startswith('map_')):
   pi=bank['map_'+method];assert np.array_equal(np.sort(pi),np.arange(D))
   precision,m=method.split('_');hit=int(sum(p[pi]==np.arange(D)))
   head=dict(language=l,condition=r,subset=j,target=n,precision=precision,method=m,hits=hit,channels=D)
   rows.append(dict(**head,**meta.get(precision,{})))
   g[r,precision,m].append(hit)
   if 'pred_'+method not in bank:continue
   for k,t in enumerate(TASKS):
    y=bank['pred_'+method][k]
    ok=y==bank['gold'][k];eq=y==bank['original'][k];fresh=bank['fresh']
    if hit==D:assert eq.all()
    a=dict(**head,task=t,n=len(ok),correct=int(sum(ok)),same=int(sum(eq)),fresh=int(sum(fresh)),fresh_correct=int(sum(ok&fresh)),fresh_same=int(sum(eq&fresh)))
    tests.append(a);by_task[r,precision,m,t].append(a)
 assert all(len(set.union(*pool))==sum(map(len,pool)) for pool in subsets.values())
 if sum(map(len,subsets.values()))==48:
  assert sum(len(set.union(*pool)) for pool in subsets.values())==24576-425
 for (cond,precision,method),values in sorted(g.items()):
  total=D*len(values)
  row=dict(condition=cond,precision=precision,method=method,runs=len(values),hits=sum(values),channels=total,rate=sum(values)/total,perfect=sum(x==D for x in values))
  print(cond,precision,method,round(row['rate']*100,2),row['perfect'],row['runs'])
  summary.append(row)
 for (cond,precision,method,task),block in sorted(by_task.items()):
  total={key:sum(z[key] for z in block) for key in ('n','correct','same','fresh','fresh_correct','fresh_same')}
  tsummary.append(dict(condition=cond,precision=precision,method=method,task=task,runs=len(block),**total,accuracy=total['correct']/total['n'],agreement=total['same']/total['n'],fresh_accuracy=total['fresh_correct']/total['fresh']))
 dump('channel_replicate_rows',rows);dump('channel_replicate_summary',summary);dump('channel_replicate_tasks',tests);dump('channel_replicate_decisions',tsummary)
if __name__=='__main__':
 flags=sys.argv[1:] or ['plain','strict','domain','size']
 if 'aggregate' not in flags:
  with np.load('../data/e5/massive_e5.npz') as e:
   tat=np.load(TAT/'tatoeba_e5.npz') if 'domain' in flags else None
   for l in LANGS:
    for case in cases(e,l,tat,flags):solve_one(e,l,*case)
   if tat is not None:tat.close()
 aggregate()
