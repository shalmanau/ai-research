"""Numerically audit the portable controls, unpack only expected result files."""
import os
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS'.split():os.environ[k]='1'
from publication import *
from pathlib import PurePosixPath
import hashlib,zipfile
SETTINGS=((512,0),(256,0),(512,2))
def unpack(path):
 with zipfile.ZipFile(path) as src:
  names={'extra_sources.json','extra_manifest.json','extra_validation.json'}
  for n,c in SETTINGS:
   names.update(f'extra{n}_{c}/{l}.{ext}' for l in LANGS for ext in ('json','npz'))
  files={str(PurePosixPath(e.filename)):e for e in src.infolist() if not e.is_dir()}
  assert set(files)==names
  assert sum(e.file_size for e in files.values())<200000000
  digests=json.loads(src.read(files['extra_sources.json']))
  for filename,digest in digests.items():
   assert Path(filename).name==filename and filename.endswith('.py')
   assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest,filename
  info=json.loads(src.read(files['extra_manifest.json']))
  assert not info['smoke']
  for name,h in info['hashes'].items():
   assert Path(name).name==name and name.startswith('massive-')
   assert hashlib.sha256(Path('data',name).read_bytes()).hexdigest()==h,name
  for name,f in files.items():
   p=ROOT/name;p.parent.mkdir(exist_ok=True,parents=True)
   p.write_bytes(src.read(f))
def audit():
 info=json.loads((ROOT/'extra_manifest.json').read_text())
 val=json.loads((ROOT/'extra_validation.json').read_text())
 assert len(val)==120
 for n in (256,512):
  selected=[]
  for s in (0,1):
   test=[d for d in val if d['size']==n and d['seed']==s]
   grid=sorted(set(z['lam'] for z in test));assert len(test)==30
   selected.append(max(grid,key=lambda v:avg([x for x in test if x['lam']==v],'score')))
  assert info['selected'][str(n)]==selected
 print('precision validation selection',info['selected'],flush=True)
 total=[];summary=[];agreement=[]
 for n,i in SETTINGS:
  root=ROOT/f'extra{n}_{i}';trial=[]
  for lang in LANGS:
   ref=np.load(ROOT/f'blind/{lang}_{i}_1.0.npz')
   source=ref['source'];target=ref['target']
   raw=np.load(root/(lang+'.npz'));u=raw['source'];v=raw['target']
   assert len(set(u)&set(v))==len(u)==len(v)==n and set(u)<=set(source)
   if n==512 and i==0:assert np.array_equal(u,source) and np.array_equal(v,target)
   rows=json.loads((root/(lang+'.json')).read_text())
   for r in rows:
    m=r['method'];p=raw[m+'_left'];q=raw[m+'_right']
    a=int((u==v[p]).sum());b=int((v==u[q]).sum())
    assert a==r['left'] and b==r['right'] and r['score']==(a+b)/(2*n)
    assert r['language']==lang and r['size']==r['n']==n and r['cohort']==i
    if m.startswith('gw_tuned'):assert info['selected'][str(n)][int('warm' in m)]==r['lambda_fixed']
    if n==512 and m=='propagate':
     old=dict(zip(source,target[ref['propagate_left']]))
     oldb=dict(zip(target,source[ref['propagate_right']]))
     same=sum(old[x]==y for x,y in zip(u,v[p]))+sum(oldb[y]==x for y,x in zip(v,u[q]))
     previous=(sum(k==w for k,w in old.items())+sum(k==w for k,w in oldb.items()))/(2*n)
     agreement.append(dict(language=lang,size=n,cohort=i,original=previous,replay=r['score'],agreed=int(same),fraction=float(same/(2*n))))
   trial.extend(rows)
  total.extend(trial)
  for m in sorted(set(r['method'] for r in trial)):
   h=[r for r in trial if r['method']==m]
   assert len(h)==16
   fields=dict(n=n,cohort=i,method=m,queries=2*len(h)*n,correct=sum(x['left']+x['right'] for x in h),score=avg(h,'score'),nonlatin7=avg([x for x in h if x['language'] in NONLATIN],'score'))
   for attr in ('steps','margin','kkt','loss','max_residual','final_residual','max_outer_residual','delta','outer'):
    if attr in h[0]:fields[attr+'_mean']=avg(h,attr);fields[attr+'_max']=max(d[attr] for d in h)
   if 'stopped' in h[0]:fields['converged']=sum(int(d['stopped']) for d in h)
   summary.append(fields)
  print('size',n,i,[(x['method'],round(100*x['score'],2)) for x in sorted(summary,key=lambda z:z['score'],reverse=True) if x['n']==n and x['cohort']==i],flush=True)
 dump('extra_all',total);dump('extra_summary',summary);dump('extra_replay',agreement)
 controls()
if __name__=='__main__':
 path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/controls/massive_controls.zip')
 if path.exists():unpack(path)
 audit()
