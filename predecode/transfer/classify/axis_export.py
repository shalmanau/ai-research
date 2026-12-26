"""Bundle only our own CNN weights and synthetic calibration templates."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import hashlib,sys,zipfile,shutil
import numpy as np
import torch as t
from pathlib import Path

t.set_num_threads(1)
root=Path('results/classify')
out=root/'axis_demo'
out.mkdir(parents=True,exist_ok=True)
files=['axis_demo.py','axis_adapter.py']
for f in files:shutil.copy(Path('classify')/f,out/f)
shutil.copy(Path('classify/axis_demo.md'),out/'README.md')
files.append('README.md')
for seed in (173,821):
    ckpt=Path(f'../data/classify/tree-cifar-{seed}.pt')
    with np.load(root/f'noise-cifar100-{seed}-4-4.npz') as row:
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==row['model_hash'].item()
    network=t.load(ckpt,map_location='cpu',weights_only=True)['cnn']
    pack={name:value.numpy() for name,value in network.items()}
    with np.load(root/f'noise-prior-{seed}-4.npz') as bank:
        pack.update(white=bank['a0.0-c85'],pink=bank['a1.0-c85'])
    fn=f'cnn-{seed}.npz'
    np.savez_compressed(out/fn,**pack)
    files.append(fn)
with zipfile.ZipFile(root/'axis_demo.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for fn in files:
        entry=zipfile.ZipInfo('axis_demo/'+fn)
        z.writestr(entry,(out/fn).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
print(root/'axis_demo.zip',hashlib.sha256((root/'axis_demo.zip').read_bytes()).hexdigest())
