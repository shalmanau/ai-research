"""Prepare and check real, compact, offline two-matrix examples without test vectors."""
import argparse,hashlib,subprocess,tempfile,sys,json
from pathlib import Path
import numpy as np
import repair_order
HERE=Path('examples')
CASES=('ru_full','ko_full','ru_small','ko_noise')
def fixtures():
 HERE.mkdir(exist_ok=True,parents=True)
 from channels import matching_inputs
 with np.load('../data/e5/massive_e5.npz') as raw:
  for name in CASES:
   lang,regime=name.split('_')
   X,U,source,target,perm,_=matching_inputs(raw,lang,regime)
   assert not set(source)&set(target)
   with np.load(f'results/channels/{name}.npz') as original:
    assert np.array_equal(original['permutation'],perm)
    assert np.array_equal(source,original['training']) and np.array_equal(target,original['calibration'])
   np.savez_compressed(HERE/(name+'.npz'),source=repair_order.correlations(X),target=repair_order.correlations(U))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');flags=parser.parse_args()
 if flags.build:fixtures()
 scores={}
 for name in CASES:
  path=HERE/(name+'.npz')
  case={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'methods':{}}
  with np.load(path,allow_pickle=False) as z:
   assert set(z.files)=={'source','target'}
   source,target=z['source'],z['target']
  with np.load(f'results/channels/{name}.npz') as original,np.load(f'results/channel_select/{name}.npz') as rest:
   for m in ['fine','selector','weak2']+(['joint'] if not name.endswith('full') else []):
    if name==CASES[0] and m=='fine':
     with tempfile.TemporaryDirectory() as d:
      dest=Path(d)/'result.npz'
      subprocess.run([sys.executable,'repair_order.py',str(path),str(dest)],check=True)
      with np.load(dest) as f:r={k:f[k] if k=='order' else f[k].item() for k in f.files}
    else:r=repair_order.align(source,target,m)
    p=r['order']
    if m=='selector':assert np.array_equal(p,rest['map_selected'])
    elif m=='weak2':
     with np.load(f'results/channel_null/{name}.npz') as low:assert np.array_equal(p,low['map_bottom2'])
    elif m=='joint':
     with np.load(f'results/channel_edges/{name}.npz') as edge:assert np.array_equal(p,edge['map_joint'])
    else:assert np.array_equal(p,original['map_'+m])
    hits=int((original['permutation'][p]==np.arange(len(p))).sum())
    case['methods'][m]=dict(hits=hits,**{k:v for k,v in r.items() if k!='order'})
  scores[name]=case
  print(name,{m:(v['hits'],v['passes_assignment']) for m,v in case['methods'].items()},flush=True)
 if flags.build:(HERE/'checks.json').write_text(json.dumps(scores,indent=2))
 else:
  old=json.loads((HERE/'checks.json').read_text())
  for name,case in scores.items():
   assert old[name]['sha256']==case['sha256']
   for method,rec in case['methods'].items():
    assert old[name]['methods'][method]['hits']==rec['hits']
if __name__=='__main__':main()
