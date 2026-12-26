"""Reproduce the command-line no-text reference example and verify held-out order keys."""
from pathlib import Path
import tempfile,subprocess,hashlib,sys,json
import numpy as np
from moment_order import align
from channel_wire import decode
HERE=Path('examples/random')
CASES=('ru','ko','ell','tha')
def build():
 HERE.mkdir(exist_ok=True,parents=True)
 with np.load('results/channel_synthetic/uniform12.npz') as raw:
  (HERE/'reference.bin').write_bytes(raw['f16'].tobytes())
 answers={}
 for l in CASES:
  with np.load(f'results/channel_packets/{l}_main.npz') as raw:
   (HERE/f'{l}.bin').write_bytes(raw['f16'].tobytes())
   answers[l]=np.argsort(raw['permutation'])
 np.savez(HERE/'answers.npz',**answers)
def run(create):
 if create:build()
 files={l:(HERE/f'{l}.bin').read_bytes() for l in ('reference',)+CASES}
 assert all(len(q)==147840 for q in files.values())
 weights={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
 checks={}
 for l in CASES:
  if l=='ru':
   with tempfile.TemporaryDirectory() as d:
    result=Path(d)/'ru.npz'
    subprocess.run([sys.executable,'wire_order.py','align',str(HERE/'reference.bin'),str(HERE/'ru.bin'),str(result),'--codec','f16','--method','moment3'],check=True)
    with np.load(result) as f:order=f['order'];ok=bool(f['passes_assignment'])
  else:
   out=align(decode(files['reference'],'f16'),decode(files[l],'f16'))
   order=out['order'];ok=out['passes_assignment']
  if create:
   with np.load(f'results/channel_synthetic_transfer/{l}_main.npz') as f:assert np.array_equal(order,f['map_uniform12'])
  with np.load(HERE/'answers.npz') as keys:hits=int((keys[l]==order).sum())
  checks[l]=dict(hits=hits,accepted=ok,first12=order[:12].tolist())
  print(l,hits,ok,checks[l]['first12'])
 report=dict(payload=147840,files=weights,checks=checks)
 path=HERE/'checks.json'
 if create:path.write_text(json.dumps(report,indent=2))
 else:assert report==json.loads(path.read_text())
if __name__=='__main__':run('--build' in sys.argv)
