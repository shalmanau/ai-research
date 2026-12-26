"""Generate and validate the Greek E5 polarity example from the held intervention."""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
import numpy as np
HERE=Path('examples/polarity')
HERE.mkdir(parents=True,exist_ok=True)
def build():
 with np.load('results/channel_polarity/main_ell.npz') as z:
  seed=int(z['seed']);p=z['permutation']
 with np.load('results/channel_packets/ell_main.npz') as z:
  raw=z['f16'];assert np.array_equal(p,z['permutation'])
 s=np.random.default_rng(seed).choice([-1,1],size=384).astype('int8')
 i,j=np.tril_indices(384)
 out=raw.view('<u2')^np.where(s[i]==s[j],0,32768).astype('<u2')
 (HERE/'greek.bin').write_bytes(out.tobytes())
 np.savez(HERE/'answers.npz',sign=s,order=np.argsort(p))
def run(create):
 if create:build()
 with np.load(HERE/'answers.npz') as f:s=f['sign'];p=f['order']
 checks=dict(packet=hashlib.sha256((HERE/'greek.bin').read_bytes()).hexdigest(),first=int(s[0]),outcomes={})
 with tempfile.TemporaryDirectory() as tmp:
  for mode in ('first','local','l1','joint'):
   result=Path(tmp)/f'{mode}.npz'
   args=[sys.executable,'signed_order.py',str(HERE/'greek.bin'),str(result)]
   if mode=='joint':args+=['--reference','examples/random/reference.bin','--first-sign',str(s[0])]
   else:args+=['--method',mode]
   subprocess.run(args,check=True)
   with np.load(result) as a:
    right=int(sum(a['relative_sign']==s));correct=max(right,384-right)
    assert bool(a['ambiguous_global_sign'])==(mode!='joint')
    assert correct==(254 if mode=='first' else 384)
    scores=dict(relative=correct)
    if mode=='joint':
     scores.update(exact_sign=int(sum(a['sign']==s)),exact_order=int(sum(a['order']==p)),consistent=bool(a['passes_assignment']))
     assert scores['exact_sign']==scores['exact_order']==384
    else:assert 'sign' not in a and 'order' not in a
   checks['outcomes'][mode]=scores
 if create:(HERE/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
 else:assert json.loads((HERE/'checks.json').read_text())==checks
 print('Validated all four Greek polarity controls:',checks)
if __name__=='__main__':run('--build' in sys.argv)
