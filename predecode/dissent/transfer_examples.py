"""Small two-matrix examples of external corpus transfer. No labels or texts in the fixtures."""
from pathlib import Path
import numpy as np
import hashlib,json,sys,tempfile,subprocess
import repair_order
HERE=Path('examples')
CASES=('tha','ell','vie')
def make():
 from channel_external import EXTERNAL,TAT
 import covariance as c
 with np.load('../data/e5/massive_e5.npz') as e,np.load(TAT/'tatoeba_e5.npz') as t:
  X=e['en_dose'];K=c.corr(X)
  for lang in CASES:
   with np.load(EXTERNAL/(lang+'.npz')) as file:
    assert np.array_equal(e['en_dose_ids'],file['training'])
    p=file['permutation']
    Y=t[lang+'_x'][file['target_rows']][:,p].copy()
    H=c.corr(Y)
    assert H.shape==(384,384)
    np.savez_compressed(HERE/(lang+'_tat.npz'),source=K,target=H)
def run(build):
 if build:make()
 all_checks={}
 for lang in CASES:
  path=HERE/(lang+'_tat.npz')
  with np.load(path,allow_pickle=False) as g:
   assert set(g.files)=={'source','target'}
   a,b=g['source'],g['target']
  current={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'methods':{}}
  for setting in ('ratios','weak2','mid'):
   if lang=='tha' and setting=='ratios':
    with tempfile.TemporaryDirectory() as d:
     f=Path(d)/'restored.npz'
     subprocess.run([sys.executable,'repair_order.py',str(path),str(f),'--mode','ratios'],check=True)
     with np.load(f) as z:result={k:z[k] if k=='order' else z[k].item() for k in z.files}
   else:result=repair_order.align(a,b,setting)
   with np.load(f'results/channel_external/{lang}.npz') as raw:
    ref=raw['map_F32_'+setting];p=raw['permutation']
    assert np.array_equal(result['order'],ref)
    count=int((p[result['order']]==np.arange(384)).sum())
   current['methods'][setting]=dict(hits=count,**{k:v for k,v in result.items() if k!='order'})
  all_checks[lang]=current
  print(lang,{k:v['hits'] for k,v in current['methods'].items()},flush=True)
 f=HERE/'transfer_checks.json'
 if build:f.write_text(json.dumps(all_checks,indent=2))
 else:
  old=json.loads(f.read_text())
  for l,current in all_checks.items():
   assert old[l]['sha256']==current['sha256']
   for method,r in current['methods'].items():assert r['hits']==old[l]['methods'][method]['hits']
if __name__=='__main__':run('--build' in sys.argv)
